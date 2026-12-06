"""Stat monoid laws, strict decode, and correctness vs brute force."""

import random
import unittest

from pointwise.errors import IncompatibleStateError
from pointwise.stats import STAT_NAMES, STAT_TYPES


def brute_force(records):
    vals = [r["value"] for r in records]
    n = len(vals)
    mean = sum(vals) / n
    var = sum((x - mean) ** 2 for x in vals) / n
    return {
        "count": n,
        "mean": mean,
        "variance": var,
        "distinct": len({r["key"] for r in records}),
    }


def fold_all(records):
    states = {n: STAT_TYPES[n].zero() for n in STAT_NAMES}
    for r in records:
        for n in STAT_NAMES:
            STAT_TYPES[n].fold(states[n], r)
    return states


class TestCorrectness(unittest.TestCase):
    def setUp(self):
        rng = random.Random(7)
        self.records = [
            {"key": f"user-{rng.randrange(50):03d}", "value": rng.uniform(0, 100)}
            for _ in range(500)
        ]

    def test_fold_matches_brute_force(self):
        states = fold_all(self.records)
        expect = brute_force(self.records)
        self.assertEqual(STAT_TYPES["count"].finalize(states["count"]), expect["count"])
        self.assertAlmostEqual(
            STAT_TYPES["mean"].finalize(states["mean"]), expect["mean"], places=9
        )
        self.assertAlmostEqual(
            STAT_TYPES["variance"].finalize(states["variance"]),
            expect["variance"],
            places=6,
        )
        self.assertEqual(
            STAT_TYPES["distinct"].finalize(states["distinct"]), expect["distinct"]
        )

    def test_sharded_merge_matches_single_fold(self):
        shards = [self.records[i::5] for i in range(5)]
        partials = [fold_all(s) for s in shards]
        expect = brute_force(self.records)
        for name in STAT_NAMES:
            t = STAT_TYPES[name]
            acc = t.zero()
            for p in partials:  # canonical order
                acc = t.merge(acc, p[name])
            got = t.finalize(acc)
            if isinstance(expect[name], float):
                self.assertAlmostEqual(got, expect[name], places=6)
            else:
                self.assertEqual(got, expect[name])

    def test_identity(self):
        x = fold_all(self.records[:20])
        for name in STAT_NAMES:
            t = STAT_TYPES[name]
            self.assertEqual(t.encode(t.merge(t.zero(), x[name])), t.encode(x[name]))
            self.assertEqual(t.encode(t.merge(x[name], t.zero())), t.encode(x[name]))

    def test_distinct_merge_is_union(self):
        a = fold_all(self.records[:100])["distinct"]
        b = fold_all(self.records[100:])["distinct"]
        merged = STAT_TYPES["distinct"].merge(a, b)
        self.assertEqual(
            STAT_TYPES["distinct"].finalize(merged),
            len({r["key"] for r in self.records}),
        )


class TestStrictDecode(unittest.TestCase):
    """The core invariant: unknown fields are never defaulted to zero."""

    def test_missing_field_raises(self):
        with self.assertRaises(IncompatibleStateError):
            STAT_TYPES["mean"].decode({"sum": 12.0})  # count unknown
        with self.assertRaises(IncompatibleStateError):
            STAT_TYPES["variance"].decode({"n": 3, "mean": 1.0})  # m2 unknown
        with self.assertRaises(IncompatibleStateError):
            STAT_TYPES["count"].decode({})
        with self.assertRaises(IncompatibleStateError):
            STAT_TYPES["distinct"].decode({})

    def test_type_validation(self):
        with self.assertRaises(IncompatibleStateError):
            STAT_TYPES["count"].decode({"n": True})  # bool is not an int
        with self.assertRaises(IncompatibleStateError):
            STAT_TYPES["count"].decode({"n": -1})
        with self.assertRaises(IncompatibleStateError):
            STAT_TYPES["mean"].decode({"sum": "lots", "count": 2})
        with self.assertRaises(IncompatibleStateError):
            STAT_TYPES["distinct"].decode({"h": "not-a-list"})
        with self.assertRaises(IncompatibleStateError):
            STAT_TYPES["distinct"].decode({"h": ["too-short"]})

    def test_unknown_fields_reported_not_fatal(self):
        t = STAT_TYPES["count"]
        payload = {"n": 4, "surprise": 1}
        self.assertEqual(t.decode(payload), {"n": 4})
        self.assertEqual(t.unknown_fields(payload), ["surprise"])

    def test_empty_partition_is_defined_not_unknown(self):
        # zero() is the algebraic identity of an empty partition: finalizing
        # it yields defined empty results, never a fabricated number.
        self.assertEqual(STAT_TYPES["count"].finalize(STAT_TYPES["count"].zero()), 0)
        self.assertIsNone(STAT_TYPES["mean"].finalize(STAT_TYPES["mean"].zero()))
        self.assertIsNone(
            STAT_TYPES["variance"].finalize(STAT_TYPES["variance"].zero())
        )
        self.assertEqual(
            STAT_TYPES["distinct"].finalize(STAT_TYPES["distinct"].zero()), 0
        )


if __name__ == "__main__":
    unittest.main()
