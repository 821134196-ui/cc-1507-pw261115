"""End-to-end job runner: dataset generation, worker pool, ingest strategy,
merge, and footprint accounting.

The two ingest strategies compared:

retain-raw
    Keep the raw partition inputs and every state file exactly as it
    arrived (mixed v1/v2, including any corrupt files). The recompute
    partition path stays available: lost or incompatible states are
    re-folded from raw input. Costs the most storage.

transcode
    Decode every arrived state immediately and re-encode it as canonical
    v2, then delete the raw inputs. Smallest retained footprint, but the
    recompute path is gone: a lost process or an undecodable state is
    unrecoverable, and a v1 state transcoded to v2 still carries no
    "distinct" state -- transcoding cannot invent data the old format
    never had.
"""

from __future__ import annotations

import json
import multiprocessing
import random
import shutil
from pathlib import Path

from .encoding import FORMAT_V2, decode_state, encode_state
from .errors import PointwiseError
from .merger import Merger, Recomputer
from .stats import STAT_NAMES
from .worker import WorkerSpec, run_worker


def generate_dataset(
    root: Path,
    num_partitions: int = 6,
    per_partition: int = 200,
    cardinality: int = 150,
    seed: int = 42,
) -> dict:
    """Write a deterministic dataset of {"key", "value"} records plus a manifest."""
    root = Path(root)
    input_dir = root / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    partitions = []
    for i in range(num_partitions):
        part = f"part-{i:03d}"
        partitions.append(part)
        with open(input_dir / f"{part}.jsonl", "w", encoding="utf-8") as fh:
            for _ in range(per_partition):
                rec = {
                    "key": f"user-{rng.randrange(cardinality):04d}",
                    "value": round(rng.uniform(0, 100), 3),
                }
                fh.write(json.dumps(rec, sort_keys=True) + "\n")
    manifest = {"partitions": partitions, "stats": list(STAT_NAMES)}
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def dir_bytes(path: Path) -> int:
    path = Path(path)
    if not path.exists():
        return 0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def run_job(root, strategy: str, worker_specs, stat_names=STAT_NAMES) -> dict:
    """Run a full job over an existing dataset directory.

    Returns a deterministic result dict: finalized stats, completeness,
    diagnostics, worker exit codes, transcode failures, and footprint.
    """
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    spool = root / "spool"
    spool.mkdir(exist_ok=True)
    input_bytes = dir_bytes(root / "input")

    # 1. Worker pool: one process per spec.
    ctx = multiprocessing.get_context("fork")
    procs = [
        ctx.Process(
            target=run_worker,
            args=(spec, str(root / "input"), str(spool), tuple(stat_names)),
        )
        for spec in worker_specs
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=60)
    worker_exit_codes = {spec.wid: p.exitcode for spec, p in zip(worker_specs, procs)}

    # 2. Ingest strategy.
    transcode_failures = []
    if strategy == "retain-raw":
        recomputer = Recomputer(
            root / "input",
            stat_names,
            [(s.wid, s.supported) for s in worker_specs],
        )
    elif strategy == "transcode":
        for f in sorted(spool.glob("*.json")):
            try:
                dec = decode_state(f.read_bytes())
                f.write_bytes(
                    encode_state(dec.partition, dec.stats, FORMAT_V2, worker="transcoder")
                )
            except PointwiseError as e:
                transcode_failures.append({"file": f.name, "error": str(e)})
        shutil.rmtree(root / "input")
        recomputer = None
    else:
        raise ValueError(f"unknown strategy {strategy!r}")

    # 3. Merge.
    merger = Merger(stat_names, recomputer=recomputer)
    outcome = merger.merge(sorted(spool.glob("*.json")), manifest["partitions"])

    # 4. Footprint: what does the strategy retain after ingest?
    spool_bytes = dir_bytes(spool)
    retained = spool_bytes + (input_bytes if strategy == "retain-raw" else 0)
    return {
        "strategy": strategy,
        "stats": outcome.stats,
        "complete": outcome.complete,
        "missing_partitions": outcome.missing_partitions,
        "coverage": outcome.coverage,
        "diagnostics": outcome.diagnostics,
        "worker_exit_codes": worker_exit_codes,
        "transcode_failures": transcode_failures,
        "footprint": {
            "raw_input_bytes": input_bytes,
            "state_bytes": spool_bytes,
            "retained_bytes": retained,
        },
    }
