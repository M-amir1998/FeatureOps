"""Observation (spine) validation and timestamp column normalization."""

from __future__ import annotations

import pyarrow as pa
import pyarrow.compute as pc

from featureops.contracts.entities import EntityDef
from featureops.contracts.schema import TS_TYPE, ObservationSchema, arrow_type
from featureops.errors import SchemaError

MAX_OBSERVATIONS = 5_000_000


def normalize_ts(table: pa.Table, name: str) -> pa.Table:
    """Ensure column ``name`` is ``timestamp[us, UTC]``; reject naive timestamps."""
    if name not in table.column_names:
        raise SchemaError(f"missing timestamp column {name}")
    col = table.column(name)
    typ = col.type
    if not pa.types.is_timestamp(typ):
        raise SchemaError(f"column {name} must be a timestamp, got {typ}")
    if typ.tz is None:
        raise SchemaError(f"column {name} has naive timestamps; a timezone is required")
    if typ != TS_TYPE:
        col = pc.cast(col, TS_TYPE)  # instant-preserving conversion to UTC/us
    idx = table.column_names.index(name)
    return table.set_column(idx, pa.field(name, TS_TYPE, nullable=False), col)


def _require_non_null(table: pa.Table, name: str) -> None:
    if table.column(name).null_count:
        raise SchemaError(f"column {name} contains nulls")


def validate_observations(
    table: pa.Table, entity: EntityDef, *, require_label: bool = False
) -> pa.Table:
    """Validate and normalize an observation table.

    * ``observation_id`` unique and non-null; entity keys non-null and typed
    * ``prediction_time`` tz-aware; ``cutoff_time`` defaults to prediction time
    * ``cutoff_time <= prediction_time`` (a later cutoff would admit future data)
    * labels are carried through but never used as features
    """
    if table.num_rows > MAX_OBSERVATIONS:
        raise SchemaError("too many observations in one request")
    for col in ("observation_id", "prediction_time", *entity.key_names):
        if col not in table.column_names:
            raise SchemaError(f"observations missing column {col}")
    table = normalize_ts(table, "prediction_time")
    if "cutoff_time" not in table.column_names:
        table = table.append_column(
            pa.field("cutoff_time", TS_TYPE, nullable=False), table.column("prediction_time")
        )
    else:
        table = normalize_ts(table, "cutoff_time")
    for col in ("observation_id", "prediction_time", "cutoff_time", *entity.key_names):
        _require_non_null(table, col)
    if table.column("observation_id").type != pa.string():
        table = table.set_column(
            table.column_names.index("observation_id"),
            "observation_id",
            pc.cast(table.column("observation_id"), pa.string()),
        )
    for key in entity.keys:
        want = arrow_type(key.dtype)
        if table.column(key.name).type != want:
            try:
                casted = pc.cast(table.column(key.name), want)
            except (pa.ArrowInvalid, pa.ArrowNotImplementedError) as exc:
                raise SchemaError(f"entity key {key.name} cannot be cast to {want}") from exc
            table = table.set_column(table.column_names.index(key.name), key.name, casted)
    n_unique = pc.count_distinct(table.column("observation_id")).as_py()
    if n_unique != table.num_rows:
        raise SchemaError("observation_id values must be unique")
    late_cutoff = pc.sum(
        pc.cast(
            pc.greater(table.column("cutoff_time"), table.column("prediction_time")), pa.int64()
        )
    ).as_py()
    if late_cutoff:
        raise SchemaError(
            "cutoff_time must not exceed prediction_time", details={"rows": int(late_cutoff)}
        )
    has_label = "label" in table.column_names
    if require_label and not has_label:
        raise SchemaError("observations require a label column")
    if "label_available_at" in table.column_names:
        col = table.column("label_available_at")
        if col.null_count < table.num_rows:
            if not pa.types.is_timestamp(col.type) or col.type.tz is None:
                raise SchemaError("label_available_at must be a tz-aware timestamp")
            if col.type != TS_TYPE:
                idx = table.column_names.index("label_available_at")
                table = table.set_column(idx, "label_available_at", pc.cast(col, TS_TYPE))
    schema = ObservationSchema(entity=entity)
    order = [f.name for f in schema.arrow_schema(with_label=has_label)]
    order = [c for c in order if c in table.column_names]
    return table.select(order)
