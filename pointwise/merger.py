"""Merger: ingests per-partition states from the spool and folds them into
global aggregates.

Principles implemented here:

* Unknown is not zero. A state that is undecodable, has an unsupported
  format version, or simply does not carry a requested stat is never
  defaulted to zero. The merger falls back to the recompute path, and if
  that is unavailable it excludes the unknown data and says so.
* Recompute partition path. If raw inputs are retained, any partition can
  be re-folded from its raw records. The merger negotiates a format
  version with the available workers and prefers the newest common one.
* Reproducibility. Partitions are folded in sorted partition-id order, so
  results and diagnostics are bit-for-bit independent of spool arrival
  order. Diagnostics carry no wall-clock timestamps or PIDs.
* Never discard usable data. If only some stats of a partition are
  recoverable, those still contribute; per-stat coverage is reported.
"""

from __future__ import annotations

import json
import multiprocessing
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from .encoding import Decoded, decode_state, negotiate
from .errors import (
    IncompatibleStateError,
    MissingPartitionError,
    NegotiationError,
    PointwiseError,
)
from .stats import STAT_TYPES
from .worker import run_recompute


class Recomputer:
    """Recomputes a partition's state from retained raw input.

    Workers are described as (wid, supported_versions). For each recompute
    the merger negotiates a format version with every candidate and prefers
    the newest common version; ties break by worker order, so the choice is
    deterministic and the diagnostics reproducible.
    """

    def __init__(self, input_dir, stat_names, workers, accepted=(1, 2)):
        self.input_dir = Path(input_dir)
        self.stat_names = tuple(stat_names)
        self.workers = [(wid, tuple(versions)) for wid, versions in workers]
        self.accepted = tuple(accepted)

    def _candidates(self):
        ranked = []
        for idx, (wid, supported) in enumerate(self.workers):
            try:
                version = negotiate(self.accepted, supported)
            except NegotiationError:
                continue
            ranked.append((-version, idx, wid, version))
        ranked.sort()  # newest version first, then declaration order
        return [(wid, version) for _, _, wid, version in ranked]

    def recompute(self, partition: str):
        """Returns (wire_bytes, negotiated_version, worker_id)."""
        if not (self.input_dir / f"{partition}.jsonl").exists():
            raise MissingPartitionError(
                f"raw input for {partition!r} was not retained"
            )
        candidates = self._candidates()
        if not candidates:
            supported = [sorted(w[1]) for w in self.workers]
            raise NegotiationError(
                f"no available worker shares a format version with the merger "
                f"(accepted={sorted(self.accepted)}, workers={supported})"
            )
        errors = []
        for wid, version in candidates:
            with tempfile.TemporaryDirectory(prefix="pointwise-recompute-") as td:
                out = Path(td) / "state.json"
                ctx = multiprocessing.get_context("fork")
                proc = ctx.Process(
                    target=run_recompute,
                    args=(
                        str(self.input_dir),
                        partition,
                        str(out),
                        self.stat_names,
                        version,
                        wid,
                    ),
                )
                proc.start()
                proc.join(timeout=60)
                if proc.exitcode == 0 and out.exists():
                    return out.read_bytes(), version, wid
                errors.append(f"{wid} exited with {proc.exitcode}")
        raise MissingPartitionError(
            f"recompute of {partition!r} failed on all candidates: {errors}"
        )


@dataclass
class MergeOutcome:
    stats: dict  # stat name -> finalized value
    complete: bool  # every expected partition fully covered by every stat
    missing_partitions: list  # partitions that contributed nothing at all
    coverage: dict  # stat name -> sorted list of contributing partitions
    diagnostics: list  # ordered, deterministic log entries

    def to_dict(self):
        return {
            "stats": self.stats,
            "complete": self.complete,
            "missing_partitions": self.missing_partitions,
            "coverage": self.coverage,
            "diagnostics": self.diagnostics,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, indent=2)


class Merger:
    def __init__(self, stat_names, accepted_versions=(1, 2), recomputer=None):
        self.stat_names = tuple(stat_names)
        self.accepted = tuple(accepted_versions)
        self.recomputer = recomputer  # None => raw inputs were not retained

    @staticmethod
    def _diag(partition, source, detail):
        return {"partition": partition, "source": source, "detail": detail}

    def merge(self, spool_files, expected_partitions) -> MergeOutcome:
        by_part = {}
        for f in spool_files:
            by_part.setdefault(Path(f).stem, Path(f))

        diagnostics = []
        collected = {name: [] for name in self.stat_names}
        coverage = {name: [] for name in self.stat_names}
        complete = True
        missing_partitions = []

        # Canonical fold order: sorted partition ids. Arrival order of the
        # spool files is irrelevant to the result.
        for part in sorted(expected_partitions):
            decoded, entries, fully_covered = self._obtain(part, by_part.get(part))
            diagnostics.extend(entries)
            complete = complete and fully_covered
            if decoded is None:
                missing_partitions.append(part)
                continue
            for name in self.stat_names:
                if name in decoded.stats:
                    collected[name].append(decoded.stats[name])
                    coverage[name].append(part)

        stats = {}
        for name in self.stat_names:
            st = STAT_TYPES[name]
            acc = st.zero()
            for partial in collected[name]:
                acc = st.merge(acc, partial)
            stats[name] = st.finalize(acc)

        return MergeOutcome(
            stats=stats,
            complete=complete,
            missing_partitions=missing_partitions,
            coverage=coverage,
            diagnostics=diagnostics,
        )

    def _obtain(self, part: str, path):
        """Resolve one partition to a decoded state.

        Returns (decoded_or_None, diagnostics, fully_covered). `decoded` may
        be partial (only some stats known) when the recompute path is
        unavailable or insufficient; partial data still contributes.
        """
        diags = []
        decoded = None
        if path is None:
            diags.append(
                self._diag(part, "lost", "no state delivered; attempting recompute")
            )
        else:
            try:
                decoded = decode_state(path.read_bytes())
            except IncompatibleStateError as e:
                diags.append(
                    self._diag(part, "incompatible", f"{e}; attempting recompute")
                )

        if decoded is not None:
            missing_stats = [n for n in self.stat_names if n not in decoded.stats]
            if not missing_stats:
                src = f"state-v{decoded.version}"
                ok = True
                if decoded.unknown_stats:
                    diags.append(
                        self._diag(
                            part, src,
                            f"dropped unknown stat(s) {list(decoded.unknown_stats)}",
                        )
                    )
                    ok = False  # producer data was dropped; say so
                if decoded.unknown_fields:
                    diags.append(
                        self._diag(
                            part, src,
                            f"ignored unknown field(s) {list(decoded.unknown_fields)}",
                        )
                    )
                diags.append(self._diag(part, src, "accepted"))
                return decoded, diags, ok
            diags.append(
                self._diag(
                    part,
                    f"state-v{decoded.version}",
                    f"format carries no state for {missing_stats}; "
                    "refusing to assume zero; attempting recompute",
                )
            )
            partial = decoded  # keep the usable stats as a fallback
        else:
            partial = None

        # Recompute partition path.
        if self.recomputer is None:
            detail = "raw input not retained; unknown stats excluded (not zero-filled)"
            if partial is not None:
                detail = (
                    "raw input not retained; contributing known stats "
                    f"{sorted(partial.stats)} only, unknown stats excluded "
                    "(not zero-filled)"
                )
            diags.append(self._diag(part, "unrecoverable", detail))
            return partial, diags, False
        try:
            raw, version, wid = self.recomputer.recompute(part)
            recomputed = decode_state(raw)
        except PointwiseError as e:
            diags.append(self._diag(part, "unrecoverable", str(e)))
            return partial, diags, False
        still_missing = [n for n in self.stat_names if n not in recomputed.stats]
        if still_missing:
            diags.append(
                self._diag(
                    part, f"recompute-v{version}",
                    f"recomputed by {wid} but format v{version} still carries no "
                    f"state for {still_missing}; contributing known stats only",
                )
            )
            return recomputed, diags, False
        diags.append(
            self._diag(
                part, f"recompute-v{version}",
                f"recomputed from retained raw input by {wid}",
            )
        )
        return recomputed, diags, True
