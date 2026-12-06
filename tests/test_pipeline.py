"""End-to-end: transition-era formats, lost processes, incompatible states,
out-of-order delivery, reproducibility, and footprint comparison."""

import json
import random
import shutil
import tempfile
import unittest
from pathlib import Path

from pointwise.errors import NegotiationError
from pointwise.merger import Merger, Recomputer
from pointwise.pipeline import generate_dataset, run_job
from pointwise.stats import STAT_NAMES
from pointwise.worker import WorkerSpec, run_worker

PARTS = [f"part-{i:03d}" for i in range(6)]
DATASET = dict(num_partitions=6, per_partition=100, cardinality=80, seed=42)


def healthy_specs():
    return [
        WorkerSpec("w0", (2,), 2, tuple(PARTS[:3])),
        WorkerSpec("w1", (1, 2), 2, tuple(PARTS[3:])),
    ]


def transition_specs():
    return [
        WorkerSpec("w-old", (1,), 1, tuple(PARTS[0:2])),
        WorkerSpec("w-new", (1, 2), 2, tuple(PARTS[2:4])),
        WorkerSpec("w-corrupt", (1, 2), 2, tuple(PARTS[4:5]), corrupt=((PARTS[4], 99),)),
        WorkerSpec("w-flaky", (1, 2), 2, tuple(PARTS[5:6]), crash_on=tuple(PARTS[5:6])),
    ]


def brute_force(root):
    records = []
    for part in PARTS:
        with open(root / "input" / f"{part}.jsonl") as fh:
            records += [json.loads(line) for line in fh if line.strip()]
    vals = [r["value"] for r in records]
    mean = sum(vals) / len(vals)
    return {
        "count": len(vals),
        "mean": mean,
        "variance": sum((x - mean) ** 2 for x in vals) / len(vals),
        "distinct": len({r["key"] for r in records}),
    }


class PipelineTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="pointwise-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def make_root(self, name):
        root = self.tmp / name
        generate_dataset(root, **DATASET)
        return root


class TestGolden(PipelineTestCase):
    def test_golden_matches_brute_force(self):
        root = self.make_root("golden")
        result = run_job(root, "retain-raw", healthy_specs())
        self.assertTrue(result["complete"])
        self.assertEqual(result["missing_partitions"], [])
        expect = brute_force(root)
        self.assertEqual(result["stats"]["count"], expect["count"])
        self.assertEqual(result["stats"]["distinct"], expect["distinct"])
        self.assertAlmostEqual(result["stats"]["mean"], expect["mean"], places=9)
        self.assertAlmostEqual(
            result["stats"]["variance"], expect["variance"], places=6
        )
        for name in STAT_NAMES:
            self.assertEqual(len(result["coverage"][name]), len(PARTS))


class TestTransitionFaults(PipelineTestCase):
    def test_retain_raw_recovers_everything(self):
        golden = run_job(self.make_root("golden"), "retain-raw", healthy_specs())
        result = run_job(self.make_root("transition"), "retain-raw", transition_specs())
        self.assertTrue(result["complete"])
        # Bit-for-bit: recomputed partitions fold the same records in the
        # same order, and the merger folds partitions in canonical order.
        self.assertEqual(result["stats"], golden["stats"])
        # The lost worker really died.
        self.assertEqual(result["worker_exit_codes"]["w-flaky"], 1)
        sources = {(d["partition"], d["source"]) for d in result["diagnostics"]}
        self.assertIn((PARTS[5], "lost"), sources)
        self.assertIn((PARTS[4], "incompatible"), sources)
        self.assertIn((PARTS[4], "recompute-v2"), sources)
        self.assertIn((PARTS[5], "recompute-v2"), sources)
        # v1 states carry no distinct stat: recomputed, never zero-filled.
        self.assertIn((PARTS[0], "state-v1"), sources)
        self.assertIn((PARTS[0], "recompute-v2"), sources)

    def test_transcode_cannot_recover(self):
        golden = run_job(self.make_root("golden"), "retain-raw", healthy_specs())
        result = run_job(self.make_root("transition"), "transcode", transition_specs())
        self.assertFalse(result["complete"])
        # Lost process + undecodable state with raw input deleted: gone.
        self.assertEqual(result["missing_partitions"], [PARTS[4], PARTS[5]])
        self.assertEqual(
            [f["file"] for f in result["transcode_failures"]], [f"{PARTS[4]}.json"]
        )
        # Transcoding v1 -> v2 cannot invent the distinct stat.
        self.assertEqual(result["coverage"]["distinct"], [PARTS[2], PARTS[3]])
        self.assertEqual(
            result["coverage"]["count"], [PARTS[0], PARTS[1], PARTS[2], PARTS[3]]
        )
        # Aggregates are honestly partial, not zero-padded to look complete.
        self.assertEqual(result["stats"]["count"], 4 * DATASET["per_partition"])
        self.assertNotEqual(result["stats"], golden["stats"])

    def test_footprint_tradeoff(self):
        retain = run_job(self.make_root("a"), "retain-raw", transition_specs())
        trans = run_job(self.make_root("b"), "transcode", transition_specs())
        fa, fb = retain["footprint"], trans["footprint"]
        self.assertEqual(fa["raw_input_bytes"], fb["raw_input_bytes"])
        self.assertGreater(fa["raw_input_bytes"], 0)
        # transcode retains only canonical states; retain-raw keeps raw + as-arrived.
        self.assertLess(fb["retained_bytes"], fa["retained_bytes"])
        self.assertEqual(fb["retained_bytes"], fb["state_bytes"])
        self.assertEqual(fa["retained_bytes"], fa["state_bytes"] + fa["raw_input_bytes"])


class TestOutOfOrderAndReproducibility(PipelineTestCase):
    def _build_spool_in_process(self, root):
        spool = root / "spool"
        spool.mkdir(exist_ok=True)
        specs = [
            WorkerSpec("w-old", (1,), 1, tuple(PARTS[0:2])),
            WorkerSpec("w-new", (1, 2), 2, tuple(PARTS[2:4])),
            WorkerSpec("w-corrupt", (1, 2), 2, tuple(PARTS[4:5]),
                       corrupt=((PARTS[4], 99),)),
            # PARTS[5] simply never delivered: lost process.
        ]
        for spec in specs:
            run_worker(spec, str(root / "input"), str(spool), STAT_NAMES)
        return spool

    def test_out_of_order_delivery_is_reproducible(self):
        root = self.make_root("order")
        spool = self._build_spool_in_process(root)
        recomputer = Recomputer(
            root / "input", STAT_NAMES, [("w-old", (1,)), ("w-new", (1, 2))]
        )
        merger = Merger(STAT_NAMES, recomputer=recomputer)
        outcomes = []
        for seed in range(5):
            files = list(spool.glob("*.json"))
            random.Random(seed).shuffle(files)
            outcomes.append(merger.merge(files, PARTS).to_json())
        self.assertTrue(all(o == outcomes[0] for o in outcomes))
        result = json.loads(outcomes[0])
        self.assertTrue(result["complete"])
        self.assertEqual(result["stats"]["count"], 6 * DATASET["per_partition"])

    def test_full_job_diagnostics_reproducible(self):
        r1 = run_job(self.make_root("run1"), "retain-raw", transition_specs())
        r2 = run_job(self.make_root("run2"), "retain-raw", transition_specs())
        self.assertEqual(r1["diagnostics"], r2["diagnostics"])
        self.assertEqual(r1["stats"], r2["stats"])
        self.assertEqual(r1["worker_exit_codes"], r2["worker_exit_codes"])


class TestDegradedRecompute(PipelineTestCase):
    def test_v1_only_recompute_worker_leaves_distinct_gap(self):
        root = self.make_root("v1only")
        spool = root / "spool"
        spool.mkdir()
        # Corrupt state for part-000; only a v1 worker is alive to recompute.
        (spool / f"{PARTS[0]}.json").write_bytes(b'{"v": 99, "partition": "x"}')
        recomputer = Recomputer(root / "input", STAT_NAMES, [("w-old", (1,))])
        outcome = Merger(STAT_NAMES, recomputer=recomputer).merge(
            sorted(spool.glob("*.json")), [PARTS[0]]
        )
        self.assertFalse(outcome.complete)
        # The recomputed v1 state still contributes what it carries.
        self.assertEqual(outcome.coverage["count"], [PARTS[0]])
        self.assertEqual(outcome.coverage["distinct"], [])
        self.assertEqual(outcome.stats["count"], DATASET["per_partition"])
        self.assertEqual(outcome.stats["distinct"], 0)  # empty set, not a guess
        self.assertEqual(outcome.missing_partitions, [])

    def test_no_common_version_is_unrecoverable(self):
        root = self.make_root("nover")
        spool = root / "spool"
        spool.mkdir()
        (spool / f"{PARTS[0]}.json").write_bytes(b'{"v": 99, "partition": "x"}')
        recomputer = Recomputer(root / "input", STAT_NAMES, [("w-x", (3,))])
        outcome = Merger(STAT_NAMES, recomputer=recomputer).merge(
            sorted(spool.glob("*.json")), [PARTS[0]]
        )
        self.assertFalse(outcome.complete)
        self.assertEqual(outcome.missing_partitions, [PARTS[0]])
        self.assertEqual(outcome.coverage["count"], [])
        self.assertTrue(
            any(d["source"] == "unrecoverable" for d in outcome.diagnostics)
        )

    def test_recomputer_negotiation_error_message(self):
        root = self.make_root("nomsg")
        recomputer = Recomputer(root / "input", STAT_NAMES, [("w-x", (3,))])
        with self.assertRaises(NegotiationError):
            recomputer.recompute(PARTS[0])


if __name__ == "__main__":
    unittest.main()
