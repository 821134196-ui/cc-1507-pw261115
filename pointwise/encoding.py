"""Versioned wire formats for partial aggregation states.

Format v1 (legacy, still emitted by old workers during the transition) --
flat object, legacy field names, no version marker, and no representation
for the "distinct" stat at all (the format predates that stat):

    {"part": "part-000", "cnt": 5, "avg_num": 10.0, "avg_den": 5,
     "var_n": 5, "var_avg": 2.0, "var_m2": 4.0}

Format v2 (current) -- self-describing envelope:

    {"v": 2, "partition": "part-000", "worker": "w0",
     "stats": {"count": {"n": 5}, "mean": {"sum": 10.0, "count": 5}, ...}}

Decoding sniffs the version ("v" present -> versioned envelope, absent ->
legacy v1) and is strict everywhere: absent required data raises
IncompatibleStateError; it is never defaulted to zero. Unknown stat names
and unknown fields are reported to the caller for diagnostics, never
silently folded into an aggregate.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from .errors import IncompatibleStateError, NegotiationError
from .stats import STAT_TYPES

FORMAT_V1 = 1
FORMAT_V2 = 2
CURRENT = FORMAT_V2

# legacy field name -> (stat name, canonical field name)
_V1_MAP = {
    "count": (("cnt",), {"cnt": "n"}),
    "mean": (("avg_num", "avg_den"), {"avg_num": "sum", "avg_den": "count"}),
    "variance": (
        ("var_n", "var_avg", "var_m2"),
        {"var_n": "n", "var_avg": "mean", "var_m2": "m2"},
    ),
    # "distinct": not representable in v1 -- its absence must be detected
    # by the merger, never read as zero.
}
_V1_KNOWN_FIELDS = {"part"} | {f for fields, _ in _V1_MAP.values() for f in fields}


@dataclass
class Decoded:
    partition: str
    version: int
    stats: dict  # canonical states that were present and valid
    unknown_stats: tuple = ()  # stat names we do not know (dropped, reported)
    unknown_fields: tuple = ()  # unexpected payload fields (reported)


def negotiate(accepted, supported) -> int:
    """Pick the highest format version both sides speak."""
    common = set(accepted) & set(supported)
    if not common:
        raise NegotiationError(
            f"no common format version: merger accepts {sorted(accepted)}, "
            f"worker supports {sorted(supported)}"
        )
    return max(common)


def encode_state(partition: str, states: dict, version: int, worker: str = "") -> bytes:
    if version == FORMAT_V2:
        payload = {
            "v": FORMAT_V2,
            "partition": partition,
            "worker": worker,
            "stats": {
                name: STAT_TYPES[name].encode(st)
                for name, st in sorted(states.items())
            },
        }
    elif version == FORMAT_V1:
        payload = {"part": partition}
        for stat_name, (legacy_fields, fmap) in _V1_MAP.items():
            if stat_name not in states:
                continue
            canonical = STAT_TYPES[stat_name].encode(states[stat_name])
            for legacy in legacy_fields:
                payload[legacy] = canonical[fmap[legacy]]
        # "distinct" silently has no v1 representation; the merger must
        # detect the gap rather than assume zero.
    else:
        raise ValueError(f"cannot encode unknown format version {version!r}")
    return json.dumps(payload, sort_keys=True).encode("utf-8")


def decode_state(raw: bytes) -> Decoded:
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as e:
        raise IncompatibleStateError(f"state is not valid UTF-8: {e}") from None
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as e:
        raise IncompatibleStateError(f"state is not valid JSON: {e}") from None
    if not isinstance(obj, dict):
        raise IncompatibleStateError("state is not a JSON object")
    if "v" in obj:
        return _decode_v2(obj)
    return _decode_v1(obj)


def _decode_v2(obj: dict) -> Decoded:
    ver = obj["v"]
    if ver != FORMAT_V2:
        raise IncompatibleStateError(f"unsupported format version {ver!r}")
    partition = obj.get("partition")
    if not isinstance(partition, str) or not partition:
        raise IncompatibleStateError("v2 state missing 'partition'")
    stats_obj = obj.get("stats")
    if not isinstance(stats_obj, dict):
        raise IncompatibleStateError("v2 state missing 'stats' object")
    stats, unknown_stats, unknown_fields = {}, [], []
    for name, payload in sorted(stats_obj.items()):
        st = STAT_TYPES.get(name)
        if st is None:
            unknown_stats.append(name)  # reported and dropped, never zero-filled
            continue
        stats[name] = st.decode(payload)  # strict: missing field -> raise
        unknown_fields += [f"stats.{name}.{f}" for f in st.unknown_fields(payload)]
    unknown_fields += sorted(set(obj) - {"v", "partition", "worker", "stats"})
    return Decoded(
        partition, FORMAT_V2, stats, tuple(unknown_stats), tuple(sorted(unknown_fields))
    )


def _decode_v1(obj: dict) -> Decoded:
    partition = obj.get("part")
    if not isinstance(partition, str) or not partition:
        raise IncompatibleStateError("v1 state missing 'part'")
    unknown_fields = sorted(set(obj) - _V1_KNOWN_FIELDS)
    stats = {}
    for stat_name, (legacy_fields, fmap) in _V1_MAP.items():
        present = [f for f in legacy_fields if f in obj]
        if not present:
            continue  # stat absent from this file; merger treats it as missing
        missing = [f for f in legacy_fields if f not in obj]
        if missing:
            raise IncompatibleStateError(
                f"v1 state for partition {partition!r} is missing field(s) "
                f"{missing}; refusing to treat unknown data as zero"
            )
        payload = {fmap[f]: obj[f] for f in legacy_fields}
        stats[stat_name] = STAT_TYPES[stat_name].decode(payload)
    return Decoded(partition, FORMAT_V1, stats, (), tuple(unknown_fields))
