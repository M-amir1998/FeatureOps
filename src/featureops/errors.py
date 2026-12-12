"""Typed errors with stable machine-readable codes.

Every failure surfaced to a caller (CLI, API, pipeline) maps to one of these
classes. There is deliberately no catch-all that converts an error into a
default feature value.
"""

from __future__ import annotations


class FeatureOpsError(Exception):
    """Base class. ``code`` is stable and used in API responses and exit codes."""

    code = "featureops_error"
    exit_code = 1

    def __init__(self, message: str, *, details: dict[str, object] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}

    def to_dict(self) -> dict[str, object]:
        return {"error": self.code, "message": self.message, "details": self.details}


class InvalidInputError(FeatureOpsError):
    code = "invalid_input"
    exit_code = 2


class SchemaError(InvalidInputError):
    code = "schema_error"


class PathPolicyError(InvalidInputError):
    code = "path_policy_violation"


class NotFoundError(FeatureOpsError):
    code = "not_found"
    exit_code = 3


class ConflictError(FeatureOpsError):
    """Same immutable identity, different content (or concurrent writer)."""

    code = "conflict"
    exit_code = 4


class IncompatibleError(FeatureOpsError):
    """Feature set / model bundle / generation versions do not match."""

    code = "incompatible"
    exit_code = 5


class MissingEntityError(FeatureOpsError):
    code = "missing_entity"
    exit_code = 6


class StaleFeatureError(FeatureOpsError):
    code = "stale_feature"
    exit_code = 6


class StoreUnavailableError(FeatureOpsError):
    code = "store_unavailable"
    exit_code = 7


class IntegrityError(FeatureOpsError):
    """Checksum mismatch, incomplete artifact, corrupted file."""

    code = "integrity_error"
    exit_code = 8


class GateFailedError(FeatureOpsError):
    code = "gate_failed"
    exit_code = 9


class LockTimeoutError(FeatureOpsError):
    code = "lock_timeout"
    exit_code = 10


class TransientError(FeatureOpsError):
    """A failure that may succeed on retry (bounded by the pipeline runner)."""

    code = "transient"
    exit_code = 11


class LeakageError(FeatureOpsError):
    code = "leakage_detected"
    exit_code = 12


class InsufficientDiskError(FeatureOpsError):
    """Not enough free disk space to write an artifact plus the safety headroom."""

    code = "insufficient_disk"
    exit_code = 13
