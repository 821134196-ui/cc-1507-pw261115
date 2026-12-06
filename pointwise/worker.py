"""Worker processes.

Each worker folds the raw records of its assigned partitions into partial
states and delivers one state file per partition to the spool directory
("pointwise delivery"). During the transition, different workers emit
different format versions. Fault-injection knobs simulate a lost process
(crash before delivery) and an incompatible state (bogus format version).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

from .encoding import encode_state
from .stats import STAT_TYPES


@dataclass(frozen=True)
class WorkerSpec:
    wid: str
    supported: tuple[int, ...]  # format versions this worker can emit
    emit: int  # format version it uses for its own output
    partitions: tuple[str, ...]
    crash_on: tuple[str, ...] = ()  # die before delivering these partitions
    corrupt: tuple[tuple[str, int], ...] = ()  # partition -> bogus version number

    def __post_init__(self):
        if self.emit not in self.supported:
            raise ValueError(
                f"worker {self.wid!r} cannot emit version {self.emit}: "
                f"supports {self.supported}"
            )


def compute_state(input_path: Path, stat_names) -> dict:
    """Fold every record of one partition into per-stat partial states."""
    types = [STAT_TYPES[n] for n in stat_names]
    states = {t.name: t.zero() for t in types}
    with open(input_path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            for t in types:
                t.fold(states[t.name], record)
    return states


def _atomic_write(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def run_worker(spec: WorkerSpec, input_dir: str, spool_dir: str, stat_names) -> None:
    """Worker process entry point."""
    corrupt = dict(spec.corrupt)
    for part in spec.partitions:
        if part in spec.crash_on:
            # Simulate a lost process: die without delivering, no cleanup.
            os._exit(1)
        states = compute_state(Path(input_dir) / f"{part}.jsonl", stat_names)
        if part in corrupt:
            payload = json.dumps(
                {"v": corrupt[part], "partition": part, "stats": {}}
            ).encode("utf-8")
        else:
            payload = encode_state(part, states, spec.emit, worker=spec.wid)
        _atomic_write(Path(spool_dir) / f"{part}.json", payload)


def run_recompute(
    input_dir: str,
    partition: str,
    out_path: str,
    stat_names,
    version: int,
    wid: str,
) -> None:
    """Recompute-path entry point: re-fold raw input and deliver the state
    in the negotiated format version."""
    states = compute_state(Path(input_dir) / f"{partition}.jsonl", tuple(stat_names))
    _atomic_write(
        Path(out_path), encode_state(partition, states, version, worker=wid)
    )
