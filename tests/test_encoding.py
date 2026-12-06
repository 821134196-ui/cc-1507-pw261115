"""Wire formats: round trips, strictness, version negotiation."""

import json
import unittest

from pointwise.encoding import (
    Decoded,
    decode_state,
    encode_state,
    negotiate,
)
from pointwise.errors import IncompatibleStateError, NegotiationError


def sample_states():
    return {
        "count": {"n": 3},
        "mean": {"sum": 6.0, "count": 3},
        "variance": {"n": 3, "mean": 2.0, "m2": 2.0},
        "distinct": {"h": {"0123456789abcdef", "fedcba9876543210"}},
    }


class TestRoundTrip(unittest.TestCase):
    def test_v2_round_trip(self):
        raw = encode_state("part-000", sample_states(), 2, worker="w0")
        dec = decode_state(raw)
        self.assertEqual(dec.version, 2)
        self.assertEqual(dec.partition, "part-000")
        self.assertEqual(dec.stats["count"], {"n": 3})
        self.assertEqual(dec.stats["mean"], {"sum": 6.0, "count": 3})
        self.assertEqual(dec.stats["variance"], {"n": 3, "mean": 2.0, "m2": 2.0})
        self.assertEqual(
            dec.stats["distinct"],
            {"h": {"0123456789abcdef", "fedcba9876543210"}},
        )
        self.assertEqual(dec.unknown_stats, ())

    def test_v1_round_trip_lacks_distinct(self):
        raw = encode_state("part-000", sample_states(), 1)
        dec = decode_state(raw)
        self.assertEqual(dec.version, 1)
        self.assertEqual(dec.stats["count"], {"n": 3})
        self.assertEqual(dec.stats["mean"], {"sum": 6.0, "count": 3})
        self.assertEqual(dec.stats["variance"], {"n": 3, "mean": 2.0, "m2": 2.0})
        # v1 cannot carry distinct: it must be absent, not zero.
        self.assertNotIn("distinct", dec.stats)

    def test_encode_rejects_unknown_version(self):
        with self.assertRaises(ValueError):
            encode_state("part-000", sample_states(), 3)


class TestStrictness(unittest.TestCase):
    def test_v1_partial_stat_is_incompatible_not_zero(self):
        # avg_num present but avg_den missing: must not default count to 0.
        raw = json.dumps({"part": "p0", "cnt": 3, "avg_num": 6.0}).encode()
        with self.assertRaises(IncompatibleStateError) as ctx:
            decode_state(raw)
        self.assertIn("avg_den", str(ctx.exception))

    def test_v1_absent_stat_is_simply_missing(self):
        # No mean fields at all: stat absent (merger will recompute), no error.
        raw = json.dumps(
            {"part": "p0", "cnt": 3, "var_n": 3, "var_avg": 2.0, "var_m2": 2.0}
        ).encode()
        dec = decode_state(raw)
        self.assertIn("count", dec.stats)
        self.assertNotIn("mean", dec.stats)

    def test_unknown_version_incompatible(self):
        for v in (0, 3, 99, "2"):
            raw = json.dumps({"v": v, "partition": "p0", "stats": {}}).encode()
            with self.assertRaises(IncompatibleStateError, msg=f"v={v!r}"):
                decode_state(raw)

    def test_garbage_incompatible(self):
        for raw in (b"\x00\xff\xfe", b"not json", b"[1,2,3]", b'"str"'):
            with self.assertRaises(IncompatibleStateError, msg=raw):
                decode_state(raw)

    def test_unknown_stat_reported_and_dropped(self):
        raw = json.dumps(
            {
                "v": 2,
                "partition": "p0",
                "stats": {"count": {"n": 1}, "p95": {"q": [1, 2]}},
            }
        ).encode()
        dec = decode_state(raw)
        self.assertEqual(dec.unknown_stats, ("p95",))
        self.assertEqual(dec.stats["count"], {"n": 1})
        self.assertNotIn("p95", dec.stats)

    def test_unknown_fields_reported(self):
        raw = json.dumps(
            {
                "v": 2,
                "partition": "p0",
                "extra": 1,
                "stats": {"count": {"n": 1, "bogus": 2}},
            }
        ).encode()
        dec = decode_state(raw)
        self.assertIn("stats.count.bogus", dec.unknown_fields)
        self.assertIn("extra", dec.unknown_fields)

    def test_v1_unknown_fields_reported(self):
        raw = json.dumps({"part": "p0", "cnt": 1, "future_field": 9}).encode()
        dec = decode_state(raw)
        self.assertEqual(dec.unknown_fields, ("future_field",))


class TestNegotiation(unittest.TestCase):
    def test_picks_highest_common(self):
        self.assertEqual(negotiate((1, 2), (1,)), 1)
        self.assertEqual(negotiate((1, 2), (1, 2)), 2)
        self.assertEqual(negotiate((1, 2), (2,)), 2)

    def test_no_common_version(self):
        with self.assertRaises(NegotiationError):
            negotiate((1, 2), (3,))
        with self.assertRaises(NegotiationError):
            negotiate((2,), ())


if __name__ == "__main__":
    unittest.main()
