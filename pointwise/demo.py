"""Demo / measurement driver: python -m pointwise.demo [workdir]

Runs the same deterministic dataset through three jobs:

  golden      -- all healthy v2 workers; reference values
  retain-raw  -- transition-era worker mix (v1 legacy, v2, one corrupt
                 state, one lost process) with raw inputs retained
  transcode   -- same worker mix, proactive transcode + raw inputs deleted

Then prints the footprint comparison and whether each strategy reproduces
the golden aggregates.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

from .pipeline import generate_dataset, run_job
from .worker import WorkerSpec

DATASET = dict(num_partitions=6, per_partition=200, cardinality=150, seed=42)


def _parts():
    return [f"part-{i:03d}" for i in range(DATASET["num_partitions"])]


def golden_specs():
    parts = _parts()
    return [
        WorkerSpec("w0", (2,), 2, tuple(parts[:3])),
        WorkerSpec("w1", (2,), 2, tuple(parts[3:])),
    ]


def transition_specs():
    parts = _parts()
    return [
        WorkerSpec("w-old", (1,), 1, tuple(parts[0:2])),  # legacy v1 worker
        WorkerSpec("w-new", (1, 2), 2, tuple(parts[2:4])),  # upgraded worker
        WorkerSpec(
            "w-corrupt", (1, 2), 2, tuple(parts[4:5]),
            corrupt=((parts[4], 99),),  # emits an incompatible state
        ),
        WorkerSpec(
            "w-flaky", (1, 2), 2, tuple(parts[5:6]),
            crash_on=tuple(parts[5:6]),  # lost process: dies before delivery
        ),
    ]


def _run(root: Path, strategy: str, specs) -> dict:
    generate_dataset(root, **DATASET)
    return run_job(root, strategy, specs)


def _fmt_stats(stats):
    return (
        f"count={stats['count']} mean={stats['mean']:.6f} "
        f"variance={stats['variance']:.6f} distinct={stats['distinct']}"
        if stats["mean"] is not None
        else str(stats)
    )


def main() -> int:
    base = Path(sys.argv[1] if len(sys.argv) > 1 else "demo-run")
    shutil.rmtree(base, ignore_errors=True)
    base.mkdir(parents=True)

    golden = _run(base / "golden", "retain-raw", golden_specs())
    retain = _run(base / "retain-raw", "retain-raw", transition_specs())
    trans = _run(base / "transcode", "transcode", transition_specs())

    print("=== dataset ===")
    print(
        f"{DATASET['num_partitions']} partitions x {DATASET['per_partition']} records, "
        f"raw input = {golden['footprint']['raw_input_bytes']} bytes"
    )
    print(f"golden (all v2, no faults): {_fmt_stats(golden['stats'])}")

    print("\n=== fault injection (transition-era worker mix) ===")
    print("workers: w-old=v1-only, w-new=v2, w-corrupt=writes version 99, "
          "w-flaky=dies before delivery")
    print(f"worker exit codes: {retain['worker_exit_codes']}")

    print("\n=== strategy comparison ===")
    header = f"{'strategy':<12} {'retained B':>10} {'state B':>8} {'complete':>8} {'recomputed':>10} {'matches golden':>14}"
    print(header)
    print("-" * len(header))
    for r in (retain, trans):
        recomputed = sum(
            1 for d in r["diagnostics"] if d["source"].startswith("recompute")
        )
        print(
            f"{r['strategy']:<12} "
            f"{r['footprint']['retained_bytes']:>10} "
            f"{r['footprint']['state_bytes']:>8} "
            f"{str(r['complete']):>8} "
            f"{recomputed:>10} "
            f"{str(r['stats'] == golden['stats']):>14}"
        )

    print("\n=== retain-raw: aggregates and diagnostics ===")
    print(_fmt_stats(retain["stats"]))
    for d in retain["diagnostics"]:
        print(f"  {d['partition']}  {d['source']:<14} {d['detail']}")

    print("\n=== transcode: what proactive transcoding cannot fix ===")
    print(_fmt_stats(trans["stats"]))
    print(f"complete={trans['complete']}  missing_partitions={trans['missing_partitions']}")
    print(f"transcode failures: {trans['transcode_failures']}")
    for name, covered in sorted(trans["coverage"].items()):
        print(f"  coverage {name:<9} {len(covered)}/{DATASET['num_partitions']} partitions")
    for d in trans["diagnostics"]:
        if d["source"] in ("lost", "incompatible", "unrecoverable"):
            print(f"  {d['partition']}  {d['source']:<14} {d['detail']}")

    print("\n=== conclusion ===")
    saved = golden["footprint"]["raw_input_bytes"]
    print(
        f"transcode retains {trans['footprint']['retained_bytes']} B vs "
        f"{retain['footprint']['retained_bytes']} B for retain-raw "
        f"(saves {saved} B of raw input, "
        f"{100 * saved // retain['footprint']['retained_bytes']}% of retained footprint), "
        f"but with faults present it cannot reproduce the golden aggregates: "
        f"transcoding cannot re-create data that was lost or never encoded."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
