"""Error types for the pointwise aggregation pipeline."""


class PointwiseError(Exception):
    """Base class for all pipeline errors."""


class IncompatibleStateError(PointwiseError):
    """A state cannot be decoded faithfully.

    Raised whenever required data is absent or malformed. The merger must
    never paper over this by defaulting the unknown data to zero; the
    partition must be recomputed from raw input or reported missing.
    """


class MissingPartitionError(PointwiseError):
    """Raw input for a partition is needed (recompute path) but unavailable."""


class NegotiationError(PointwiseError):
    """Merger and worker share no mutually supported format version."""
