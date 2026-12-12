"""Vectorized validation of raw source event batches.

Input rows may lack ``revision`` (defaults to 0), ``ingested_at`` (set from
the pipeline clock) and ``content_hash`` (computed here). Each rejected row
gets exactly one reason code (the first failing check in priority order).
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
from dataclasses import dataclass, field

import pyarrow as pa
import pyarrow.compute as pc

from featureops.contracts.observations import normalize_ts
from featureops.contracts.schema import EVENT_ID_RE, TS_TYPE, SourceSchema, arrow_type
from featureops.errors import SchemaError
from featureops.timeutil import ensure_utc, parse_duration

MAX_BATCH_ROWS = 2_000_000
QUARANTINE_SAMPLE = 20


@dataclass
class ValidationResult:
    accepted: pa.Table
    rejected: pa.Table  # original columns + "reason"
    reason_counts: dict[str, int] = field(default_factory=dict)
    duplicate_identical: int = 0

    @property
    def n_accepted(self) -> int:
        return int(self.accepted.num_rows)

    @property
    def n_rejected(self) -> int:
        return int(self.rejected.num_rows)


def _ts_us(value: object) -> int | None:
    if value is None:
        return None
    assert isinstance(value, dt.datetime)
    v = ensure_utc(value)
    epoch = dt.datetime(1970, 1, 1, tzinfo=dt.UTC)
    d = v - epoch
    return (d.days * 86400 + d.seconds) * 1_000_000 + d.microseconds


def row_content_hash(row: dict[str, object], schema: SourceSchema) -> str:
    """Digest of the row's meaning; excludes operational ``ingested_at``."""
    payload: list[object] = [row["event_id"], row["revision"]]
    payload += [row[k] for k in schema.entity.key_names]
    payload += [_ts_us(row["event_time"]), _ts_us(row["available_at"])]
    for f in schema.fields:
        v = row.get(f.name)
        if isinstance(v, float) and not math.isfinite(v):
            v = repr(v)
        payload.append(v)
    text = json.dumps(payload, separators=(",", ":"), ensure_ascii=True, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:32]


def _cast(table: pa.Table, name: str, typ: pa.DataType) -> pa.Table:
    col = table.column(name)
    if col.type == typ:
        return table
    try:
        casted = pc.cast(col, typ)
    except (pa.ArrowInvalid, pa.ArrowNotImplementedError) as exc:
        raise SchemaError(f"column {name} cannot be cast to {typ}") from exc
    return table.set_column(table.column_names.index(name), name, casted)


def validate_events(
    raw: pa.Table, schema: SourceSchema, *, ingested_at: dt.datetime
) -> ValidationResult:
    """Validate a raw batch. Schema-level problems raise; row problems quarantine."""
    if raw.num_rows > MAX_BATCH_ROWS:
        raise SchemaError(f"batch exceeds {MAX_BATCH_ROWS} rows; split it")
    ingested_at = ensure_utc(ingested_at)
    table = raw
    required = ["event_id", *schema.entity.key_names, "event_time", "available_at"]
    missing = [c for c in required if c not in table.column_names]
    if missing:
        raise SchemaError(f"batch missing required columns: {missing}")
    unknown = set(table.column_names) - set(schema.column_order())
    if unknown:
        raise SchemaError(f"batch has undeclared columns: {sorted(unknown)}")
    n = table.num_rows
    if "revision" not in table.column_names:
        table = table.append_column("revision", pa.array([0] * n, pa.int64()))
    if "ingested_at" in table.column_names:
        table = table.drop_columns(["ingested_at"])
    if "content_hash" in table.column_names:
        table = table.drop_columns(["content_hash"])
    table = table.append_column(
        pa.field("ingested_at", TS_TYPE, nullable=False), pa.array([ingested_at] * n, TS_TYPE)
    )
    for f in schema.fields:
        if f.name not in table.column_names:
            if not f.nullable:
                raise SchemaError(f"batch missing non-nullable field {f.name}")
            table = table.append_column(f.name, pa.nulls(n, arrow_type(f.dtype)))
    table = normalize_ts(table, "event_time")
    table = normalize_ts(table, "available_at")
    table = _cast(table, "event_id", pa.string())
    table = _cast(table, "revision", pa.int64())
    for k in schema.entity.keys:
        table = _cast(table, k.name, arrow_type(k.dtype))
    for f in schema.fields:
        table = _cast(table, f.name, arrow_type(f.dtype))

    reason = pa.nulls(n, pa.string())

    def mark(mask: pa.ChunkedArray | pa.Array, code: str) -> None:
        nonlocal reason
        mask = pc.fill_null(mask, False)
        reason = pc.if_else(pc.and_(mask, pc.is_null(reason)), pa.scalar(code), reason)

    eid = table.column("event_id")
    mark(pc.is_null(eid), "null_event_id")
    mark(pc.invert(pc.match_substring_regex(eid, EVENT_ID_RE.pattern)), "bad_event_id")
    for k in schema.entity.keys:
        col = table.column(k.name)
        mark(pc.is_null(col), "null_entity_key")
        if k.dtype == "string":
            lens = pc.utf8_length(col)
            mark(pc.or_(pc.less(lens, 1), pc.greater(lens, 128)), "bad_entity_key")
    rev = table.column("revision")
    mark(pc.is_null(rev), "null_revision")
    mark(pc.less(rev, 0), "negative_revision")
    if not schema.revisions_supported:
        mark(pc.greater(rev, 0), "revisions_not_supported")
    et, av = table.column("event_time"), table.column("available_at")
    mark(pc.is_null(et), "null_event_time")
    mark(pc.is_null(av), "null_available_at")
    mark(pc.less(av, et), "available_before_event")
    horizon = ingested_at + parse_duration(schema.max_ingest_clock_skew)
    mark(pc.greater(av, pa.scalar(horizon, TS_TYPE)), "available_in_future")
    for f in schema.fields:
        col = table.column(f.name)
        if not f.nullable:
            mark(pc.is_null(col), f"null_{f.name}")
        if f.dtype == "float64":
            mark(pc.invert(pc.is_finite(col)), f"non_finite_{f.name}")
        if f.min_value is not None:
            mark(pc.less(col, f.min_value), f"out_of_range_{f.name}")
        if f.max_value is not None:
            mark(pc.greater(col, f.max_value), f"out_of_range_{f.name}")
        if f.dtype == "string":
            mark(pc.greater(pc.utf8_length(col), f.max_length), f"too_long_{f.name}")
            if f.categories is not None:
                allowed = pa.array(list(f.categories), pa.string())
                isin = pc.is_in(col, value_set=allowed)
                mark(pc.and_(pc.invert(isin), pc.is_valid(col)), f"unknown_category_{f.name}")

    # content hash for valid rows (python loop; bounded by MAX_BATCH_ROWS)
    rows = table.to_pylist()
    reasons = reason.to_pylist()
    hashes: list[str] = []
    for row, r in zip(rows, reasons, strict=True):
        hashes.append(row_content_hash(row, schema) if r is None else "")
    table = table.append_column(
        pa.field("content_hash", pa.string(), nullable=False), pa.array(hashes, pa.string())
    )

    # duplicates within the batch: identical -> keep first, different -> conflict
    first_seen: dict[tuple[str, int], str] = {}
    keep = [r is None for r in reasons]
    dup_identical = 0
    conflicted: set[tuple[str, int]] = set()
    for i, (row, r) in enumerate(zip(rows, reasons, strict=True)):
        if r is not None:
            continue
        ident = (str(row["event_id"]), int(row["revision"]))
        if ident in first_seen:
            h = first_seen[ident]
            if h == hashes[i]:
                keep[i] = False
                dup_identical += 1
            else:
                conflicted.add(ident)
        else:
            first_seen[ident] = hashes[i]
    if conflicted:
        for i, row in enumerate(rows):
            if reasons[i] is None and (str(row["event_id"]), int(row["revision"])) in conflicted:
                reasons[i] = "conflicting_duplicate_in_batch"
                keep[i] = False
    reason_arr = pa.array(reasons, pa.string())
    accepted_mask = pa.array(keep, pa.bool_())
    rejected_mask = pc.is_valid(reason_arr)
    ordered = table.select(schema.column_order())
    accepted = ordered.filter(accepted_mask).cast(schema.arrow_schema())
    rejected = table.filter(rejected_mask).append_column("reason", reason_arr.filter(rejected_mask))
    counts: dict[str, int] = {}
    for r in reason_arr.filter(rejected_mask).to_pylist():
        counts[str(r)] = counts.get(str(r), 0) + 1
    return ValidationResult(accepted, rejected, counts, dup_identical)
