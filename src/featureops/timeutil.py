"""UTC time handling, durations and injectable clocks.

Conventions
-----------
* All timestamps are timezone-aware UTC with microsecond precision.
* Naive datetimes are rejected: the source contract must state a timezone.
* Durations are written as ``<int><unit>`` with unit in ``s, m, h, d``.
"""

from __future__ import annotations

import datetime as dt
import re
from typing import Protocol

from featureops.errors import InvalidInputError

UTC = dt.UTC
EPOCH = dt.datetime(1970, 1, 1, tzinfo=UTC)
_DURATION_RE = re.compile(r"^([1-9][0-9]{0,6})([smhd])$")
_UNIT_SECONDS = {"s": 1, "m": 60, "h": 3600, "d": 86400}
MAX_DURATION = dt.timedelta(days=3660)


def ensure_utc(value: dt.datetime, *, field: str = "timestamp") -> dt.datetime:
    """Return ``value`` converted to UTC; reject naive datetimes."""
    if value.tzinfo is None or value.tzinfo.utcoffset(value) is None:
        raise InvalidInputError(f"{field} must be timezone-aware (got naive datetime)")
    return value.astimezone(UTC)


def parse_utc(value: str | dt.datetime, *, field: str = "timestamp") -> dt.datetime:
    """Parse an ISO-8601 string (or datetime) with explicit offset into UTC."""
    if isinstance(value, dt.datetime):
        return ensure_utc(value, field=field)
    if not isinstance(value, str) or len(value) > 64:
        raise InvalidInputError(f"{field} must be an ISO-8601 string")
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = dt.datetime.fromisoformat(text)
    except ValueError as exc:
        raise InvalidInputError(f"{field} is not a valid ISO-8601 timestamp: {value!r}") from exc
    return ensure_utc(parsed, field=field)


def to_us(value: dt.datetime) -> int:
    """Epoch microseconds of an aware datetime."""
    delta = ensure_utc(value) - EPOCH
    return (delta.days * 86400 + delta.seconds) * 1_000_000 + delta.microseconds


def from_us(us: int) -> dt.datetime:
    return EPOCH + dt.timedelta(microseconds=int(us))


def iso(value: dt.datetime) -> str:
    """Canonical ISO string, always UTC with ``Z`` suffix and microseconds."""
    return ensure_utc(value).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def parse_duration(text: str) -> dt.timedelta:
    """Parse ``7d``/``24h``/``30m``/``45s`` into a positive timedelta."""
    if not isinstance(text, str):
        raise InvalidInputError("duration must be a string like '7d'")
    match = _DURATION_RE.match(text.strip())
    if not match:
        raise InvalidInputError(f"invalid duration {text!r}; expected <int><s|m|h|d>")
    seconds = int(match.group(1)) * _UNIT_SECONDS[match.group(2)]
    duration = dt.timedelta(seconds=seconds)
    if duration > MAX_DURATION:
        raise InvalidInputError(f"duration {text!r} exceeds maximum of {MAX_DURATION.days} days")
    return duration


def duration_seconds(text: str) -> int:
    return int(parse_duration(text).total_seconds())


class Clock(Protocol):
    def now(self) -> dt.datetime: ...


class SystemClock:
    def now(self) -> dt.datetime:
        return dt.datetime.now(UTC)


class FixedClock:
    """Deterministic clock for tests and reproducible demo runs."""

    def __init__(self, at: dt.datetime) -> None:
        self._at = ensure_utc(at)

    def now(self) -> dt.datetime:
        return self._at

    def advance(self, delta: dt.timedelta) -> None:
        self._at = self._at + delta

    def set(self, at: dt.datetime) -> None:
        self._at = ensure_utc(at)
