"""Mergeable aggregation states.

Each stat type forms a commutative monoid: partial states from different
partitions combine via merge() in any order and yield the same answer.
(The merger additionally folds partitions in a canonical sorted order so
that floating-point results are bit-for-bit reproducible regardless of
arrival order.)

Wire rule: decode() is strict. A missing required field raises
IncompatibleStateError -- it is NEVER defaulted to zero. zero() below is
the algebraic identity of an *empty* partition, which is a defined value,
not a guess about unknown data.
"""

from __future__ import annotations

import hashlib
from typing import Any

from .errors import IncompatibleStateError


def _is_int(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _is_num(x: Any) -> bool:
    return _is_int(x) or isinstance(x, float)


def _is_hex16(x: Any) -> bool:
    return (
        isinstance(x, str)
        and len(x) == 16
        and all(c in "0123456789abcdef" for c in x)
    )


class StatType:
    """A mergeable statistic with a strict wire representation."""

    name: str = ""
    fields: tuple[str, ...] = ()

    def zero(self) -> dict:
        raise NotImplementedError

    def fold(self, state: dict, record: dict) -> dict:
        raise NotImplementedError

    def merge(self, a: dict, b: dict) -> dict:
        raise NotImplementedError

    def encode(self, state: dict) -> dict:
        raise NotImplementedError

    def finalize(self, state: dict):
        raise NotImplementedError

    def decode(self, payload: Any) -> dict:
        if not isinstance(payload, dict):
            raise IncompatibleStateError(
                f"{self.name}: payload is not a JSON object"
            )
        missing = [f for f in self.fields if f not in payload]
        if missing:
            raise IncompatibleStateError(
                f"{self.name}: missing field(s) {missing}; "
                "refusing to treat unknown data as zero"
            )
        return self._checked(payload)

    def _checked(self, payload: dict) -> dict:
        raise NotImplementedError

    def unknown_fields(self, payload: Any) -> list[str]:
        if not isinstance(payload, dict):
            return []
        return sorted(set(payload) - set(self.fields))


class Count(StatType):
    name = "count"
    fields = ("n",)

    def zero(self):
        return {"n": 0}

    def fold(self, state, record):
        state["n"] += 1
        return state

    def merge(self, a, b):
        return {"n": a["n"] + b["n"]}

    def encode(self, state):
        return {"n": state["n"]}

    def finalize(self, state):
        return state["n"]

    def _checked(self, payload):
        n = payload["n"]
        if not _is_int(n) or n < 0:
            raise IncompatibleStateError(f"count.n must be a non-negative int, got {n!r}")
        return {"n": n}


class Mean(StatType):
    name = "mean"
    fields = ("sum", "count")

    def zero(self):
        return {"sum": 0.0, "count": 0}

    def fold(self, state, record):
        state["sum"] += float(record["value"])
        state["count"] += 1
        return state

    def merge(self, a, b):
        return {"sum": a["sum"] + b["sum"], "count": a["count"] + b["count"]}

    def encode(self, state):
        return {"sum": state["sum"], "count": state["count"]}

    def finalize(self, state):
        if state["count"] == 0:
            return None
        return state["sum"] / state["count"]

    def _checked(self, payload):
        s, c = payload["sum"], payload["count"]
        if not _is_num(s):
            raise IncompatibleStateError(f"mean.sum must be a number, got {s!r}")
        if not _is_int(c) or c < 0:
            raise IncompatibleStateError(f"mean.count must be a non-negative int, got {c!r}")
        return {"sum": float(s), "count": c}


class Variance(StatType):
    """Welford state; Chan et al. parallel merge. Finalizes to population variance."""

    name = "variance"
    fields = ("n", "mean", "m2")

    def zero(self):
        return {"n": 0, "mean": 0.0, "m2": 0.0}

    def fold(self, state, record):
        x = float(record["value"])
        state["n"] += 1
        delta = x - state["mean"]
        state["mean"] += delta / state["n"]
        state["m2"] += delta * (x - state["mean"])
        return state

    def merge(self, a, b):
        n = a["n"] + b["n"]
        if n == 0:
            return self.zero()
        delta = b["mean"] - a["mean"]
        return {
            "n": n,
            "mean": a["mean"] + delta * b["n"] / n,
            "m2": a["m2"] + b["m2"] + delta * delta * a["n"] * b["n"] / n,
        }

    def encode(self, state):
        return {"n": state["n"], "mean": state["mean"], "m2": state["m2"]}

    def finalize(self, state):
        if state["n"] == 0:
            return None
        return state["m2"] / state["n"]

    def _checked(self, payload):
        n, mean, m2 = payload["n"], payload["mean"], payload["m2"]
        if not _is_int(n) or n < 0:
            raise IncompatibleStateError(f"variance.n must be a non-negative int, got {n!r}")
        if not _is_num(mean) or not _is_num(m2):
            raise IncompatibleStateError("variance.mean/m2 must be numbers")
        return {"n": n, "mean": float(mean), "m2": float(m2)}


class Distinct(StatType):
    """Exact distinct count over 64-bit blake2b hashes of record keys.

    Deterministic across processes (no salted hash()). Internal state is a
    set; the wire form is a sorted list so encodings are canonical.
    """

    name = "distinct"
    fields = ("h",)

    @staticmethod
    def _hash(key: Any) -> str:
        return hashlib.blake2b(str(key).encode("utf-8"), digest_size=8).hexdigest()

    def zero(self):
        return {"h": set()}

    def fold(self, state, record):
        state["h"].add(self._hash(record["key"]))
        return state

    def merge(self, a, b):
        return {"h": set(a["h"]) | set(b["h"])}

    def encode(self, state):
        return {"h": sorted(state["h"])}

    def finalize(self, state):
        return len(state["h"])

    def _checked(self, payload):
        h = payload["h"]
        if not isinstance(h, list) or not all(_is_hex16(x) for x in h):
            raise IncompatibleStateError(
                "distinct.h must be a list of 16-char hex hashes"
            )
        return {"h": set(h)}


ALL_STATS: tuple[StatType, ...] = (Count(), Mean(), Variance(), Distinct())
STAT_TYPES: dict[str, StatType] = {s.name: s for s in ALL_STATS}
STAT_NAMES: tuple[str, ...] = tuple(STAT_TYPES)
