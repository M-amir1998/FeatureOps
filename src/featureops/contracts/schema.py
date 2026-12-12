"""Source event schemas and observation schemas.

Every source event row carries system columns:

* ``event_id``      logical event identity (string)
* ``revision``      correction number, 0 for the original record (int64 >= 0)
* entity key fields (as declared by the entity)
* ``event_time``    when the event happened in the modeled world (UTC, us)
* ``available_at``  when the event first became usable by the modeled system
* ``ingested_at``   when this pipeline received/persisted it (pipeline clock)
* ``content_hash``  digest of the row's meaning (all columns except ingested_at)

plus typed payload fields. ``available_at >= event_time`` is required.
``ingested_at`` is operational metadata and is excluded from content identity.
"""

from __future__ import annotations

import re
from typing import Literal

import pyarrow as pa
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from featureops.contracts.entities import EntityDef
from featureops.hashing import content_digest
from featureops.paths import validate_identifier

FieldType = Literal["string", "int64", "float64", "bool"]
SYSTEM_COLUMNS = (
    "event_id",
    "revision",
    "event_time",
    "available_at",
    "ingested_at",
    "content_hash",
)
OBS_SYSTEM_COLUMNS = ("observation_id", "prediction_time", "cutoff_time")
TS_TYPE = pa.timestamp("us", tz="UTC")
_ARROW = {
    "string": pa.string(),
    "int64": pa.int64(),
    "float64": pa.float64(),
    "bool": pa.bool_(),
}
EVENT_ID_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,96}$")


def arrow_type(dtype: str) -> pa.DataType:
    return _ARROW[dtype]


class FieldSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    name: str
    dtype: FieldType
    nullable: bool = True
    categories: tuple[str, ...] | None = None
    min_value: float | None = None
    max_value: float | None = None
    max_length: int = Field(default=256, ge=1, le=4096)

    @field_validator("name")
    @classmethod
    def _name(cls, v: str) -> str:
        validate_identifier(v, kind="field name")
        if v in SYSTEM_COLUMNS or v in OBS_SYSTEM_COLUMNS:
            raise ValueError(f"{v} is a reserved system column")
        return v

    @model_validator(mode="after")
    def _check(self) -> FieldSpec:
        if self.categories is not None and self.dtype != "string":
            raise ValueError("categories only apply to string fields")
        if (self.min_value is not None or self.max_value is not None) and self.dtype not in (
            "int64",
            "float64",
        ):
            raise ValueError("min/max only apply to numeric fields")
        return self


class SourceSchema(BaseModel):
    """Contract of one event source."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    source_id: str
    entity: EntityDef
    fields: tuple[FieldSpec, ...] = Field(min_length=1, max_length=64)
    schema_version: int = Field(default=1, ge=1)
    revisions_supported: bool = True
    max_ingest_clock_skew: str = "5m"
    description: str = ""

    @field_validator("source_id")
    @classmethod
    def _sid(cls, v: str) -> str:
        return validate_identifier(v, kind="source id")

    @model_validator(mode="after")
    def _unique(self) -> SourceSchema:
        names = [f.name for f in self.fields] + list(self.entity.key_names)
        if len(set(names)) != len(names):
            raise ValueError("duplicate field names (payload fields vs entity keys)")
        return self

    def field(self, name: str) -> FieldSpec:
        for f in self.fields:
            if f.name == name:
                return f
        raise KeyError(name)

    @property
    def field_names(self) -> tuple[str, ...]:
        return tuple(f.name for f in self.fields)

    def column_order(self) -> list[str]:
        return [
            "event_id",
            "revision",
            *self.entity.key_names,
            "event_time",
            "available_at",
            "ingested_at",
            "content_hash",
            *self.field_names,
        ]

    def arrow_schema(self) -> pa.Schema:
        cols: list[pa.Field] = [
            pa.field("event_id", pa.string(), nullable=False),
            pa.field("revision", pa.int64(), nullable=False),
        ]
        for k in self.entity.keys:
            cols.append(pa.field(k.name, arrow_type(k.dtype), nullable=False))
        cols += [
            pa.field("event_time", TS_TYPE, nullable=False),
            pa.field("available_at", TS_TYPE, nullable=False),
            pa.field("ingested_at", TS_TYPE, nullable=False),
            pa.field("content_hash", pa.string(), nullable=False),
        ]
        for f in self.fields:
            cols.append(pa.field(f.name, arrow_type(f.dtype), nullable=f.nullable))
        return pa.schema(cols)

    def fingerprint(self) -> str:
        return content_digest(self.model_dump(mode="json"))


class ObservationSchema(BaseModel):
    """Training/inference observation rows (spine for point-in-time joins).

    Columns: ``observation_id`` (unique), entity keys, ``prediction_time``,
    ``cutoff_time`` (knowledge cutoff, defaults to prediction_time and must
    not exceed it), optional ``label`` and ``label_available_at``.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)
    entity: EntityDef
    label_dtype: Literal["int64", "float64"] | None = "int64"

    def arrow_schema(self, with_label: bool = True) -> pa.Schema:
        cols: list[pa.Field] = [pa.field("observation_id", pa.string(), nullable=False)]
        for k in self.entity.keys:
            cols.append(pa.field(k.name, arrow_type(k.dtype), nullable=False))
        cols += [
            pa.field("prediction_time", TS_TYPE, nullable=False),
            pa.field("cutoff_time", TS_TYPE, nullable=False),
        ]
        if with_label and self.label_dtype is not None:
            cols += [
                pa.field("label", arrow_type(self.label_dtype), nullable=True),
                pa.field("label_available_at", TS_TYPE, nullable=True),
            ]
        return pa.schema(cols)
