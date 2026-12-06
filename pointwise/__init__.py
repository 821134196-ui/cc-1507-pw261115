"""pointwise: local multi-worker aggregation across a format transition.

Public surface:
  stats      -- mergeable partial states (count, mean, variance, distinct)
  encoding   -- versioned wire formats (v1 legacy, v2 envelope), negotiation
  worker     -- worker processes and the recompute entry point
  merger     -- strict merging, recompute partition path, diagnostics
  pipeline   -- dataset generation, job runner, footprint accounting
"""

from .encoding import FORMAT_V1, FORMAT_V2, Decoded, decode_state, encode_state, negotiate
from .errors import (
    IncompatibleStateError,
    MissingPartitionError,
    NegotiationError,
    PointwiseError,
)
from .merger import Merger, MergeOutcome, Recomputer
from .stats import STAT_NAMES, STAT_TYPES
from .worker import WorkerSpec

__version__ = "0.1.0"

__all__ = [
    "FORMAT_V1",
    "FORMAT_V2",
    "Decoded",
    "decode_state",
    "encode_state",
    "negotiate",
    "IncompatibleStateError",
    "MissingPartitionError",
    "NegotiationError",
    "PointwiseError",
    "Merger",
    "MergeOutcome",
    "Recomputer",
    "STAT_NAMES",
    "STAT_TYPES",
    "WorkerSpec",
]
