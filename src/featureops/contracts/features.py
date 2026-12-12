"""Declarative feature definitions (constrained DSL, no arbitrary code).

A feature set binds one entity and one source. Each feature is one of a
small set of trusted transforms that compile to parameterized SQL (offline,
see ``featureops.offline.historical``) and to an independent Python oracle.

Semantics (identical offline and online; see docs/temporal-semantics.md)
------------------------------------------------------------------------
For an observation with prediction time ``t`` and knowledge cutoff ``k``:

* an event revision is *visible* iff ``available_at <= k`` and no higher
  revision of the same ``event_id`` has ``available_at <= k``;
* a visible event is *in window* iff ``t - window < event_time <= t``
  (``window_upper: exclusive`` uses ``event_time < t``);
* filters (AND of simple predicates) select which in-window events count.

Transforms over the selected events:

=================  ==========================================  ==============
transform          value                                       empty window
=================  ==========================================  ==============
count              number of events                            0
distinct_count     distinct non-null ``field`` values          0
sum                sum of non-null ``field`` values            0
mean/min/max       over non-null ``field`` values              null
latest             ``field`` of the latest event with non-null  null
                   field (order: event_time desc, event_id desc)
recency            ``(t - max(event_time))`` in ``unit``        null
ratio              ``inputs[0] / inputs[1]`` (same set)        null if either
                   zero denominator -> null or 0                input null
=================  ==========================================  ==============

``missing: {policy: default, value: X}`` replaces a null result with ``X``.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from featureops.contracts.schema import SYSTEM_COLUMNS, SourceSchema
from featureops.errors import InvalidInputError
from featureops.hashing import content_digest
from featureops.paths import validate_identifier
from featureops.timeutil import parse_duration

TRANSFORM_VERSION = "1"
TransformKind = Literal[
    "count", "distinct_count", "sum", "mean", "min", "max", "latest", "recency", "ratio"
]
ValueType = Literal["int64", "float64", "string", "bool"]
FilterOp = Literal["eq", "ne", "in", "gt", "ge", "lt", "le", "is_null", "not_null"]
Scalar = str | int | float | bool
NEEDS_FIELD = {"distinct_count", "sum", "mean", "min", "max", "latest"}
NUMERIC = {"int64", "float64"}
RESERVED_PREFIX = "_"


class Filter(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    field: str
    op: FilterOp
    value: Scalar | tuple[Scalar, ...] | None = None

    @field_validator("field")
    @classmethod
    def _f(cls, v: str) -> str:
        return validate_identifier(v, kind="filter field")

    @model_validator(mode="after")
    def _shape(self) -> Filter:
        if self.op in ("is_null", "not_null"):
            if self.value is not None:
                raise ValueError(f"filter op {self.op} takes no value")
        elif self.op == "in":
            if not isinstance(self.value, tuple) or not 1 <= len(self.value) <= 64:
                raise ValueError("filter op 'in' needs a list of 1..64 values")
        elif self.value is None or isinstance(self.value, tuple):
            raise ValueError(f"filter op {self.op} needs a single value")
        return self


class MissingPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    policy: Literal["null", "default"] = "null"
    value: Scalar | None = None

    @model_validator(mode="after")
    def _v(self) -> MissingPolicy:
        if self.policy == "default" and self.value is None:
            raise ValueError("missing policy 'default' requires a value")
        if self.policy == "null" and self.value is not None:
            raise ValueError("missing policy 'null' takes no value")
        return self


class FeatureDef(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    name: str
    transform: TransformKind
    field: str | None = None
    window: str | None = None
    filters: tuple[Filter, ...] = Field(default=(), max_length=8)
    inputs: tuple[str, str] | None = None
    zero_denominator: Literal["null", "zero"] = "null"
    unit: Literal["s", "m", "h", "d"] = "h"
    dtype: ValueType
    missing: MissingPolicy = MissingPolicy()
    description: str = ""

    @field_validator("name")
    @classmethod
    def _n(cls, v: str) -> str:
        validate_identifier(v, kind="feature name")
        if v.startswith(RESERVED_PREFIX) or v in SYSTEM_COLUMNS:
            raise ValueError(f"feature name {v} is reserved")
        return v

    @model_validator(mode="after")
    def _shape(self) -> FeatureDef:
        t = self.transform
        if t == "ratio":
            if self.inputs is None or self.window is not None or self.field is not None:
                raise ValueError("ratio needs inputs=[numerator, denominator] and no field/window")
            if self.filters:
                raise ValueError("ratio takes no filters (filter its inputs)")
        else:
            if self.inputs is not None:
                raise ValueError(f"{t} takes no inputs")
            if self.window is None:
                raise ValueError(f"{t} requires a window (bounded lookback)")
            parse_duration(self.window)
            if t in NEEDS_FIELD and self.field is None:
                raise ValueError(f"{t} requires a field")
            if t in ("count", "recency") and self.field is not None:
                raise ValueError(f"{t} takes no field (use filters)")
        return self

    def window_seconds(self) -> int:
        return int(parse_duration(self.window).total_seconds()) if self.window else 0

    def semantic_content(self) -> dict[str, Any]:
        d = self.model_dump(mode="json")
        d.pop("description", None)
        return d


class FeatureSetDef(BaseModel):
    """A versioned, immutable group of features over one entity and source."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    name: str
    version: int = Field(ge=1, le=999_999)
    entity: str
    source: str
    source_schema_version: int = Field(default=1, ge=1)
    ttl: str = "36h"
    window_upper: Literal["inclusive", "exclusive"] = "inclusive"
    features: tuple[FeatureDef, ...] = Field(min_length=1, max_length=128)
    owner: str = ""
    description: str = ""
    tags: tuple[str, ...] = ()

    @field_validator("name", "entity", "source")
    @classmethod
    def _ids(cls, v: str) -> str:
        return validate_identifier(v)

    @field_validator("ttl")
    @classmethod
    def _ttl(cls, v: str) -> str:
        parse_duration(v)
        return v

    @model_validator(mode="after")
    def _graph(self) -> FeatureSetDef:
        names = [f.name for f in self.features]
        if len(set(names)) != len(names):
            raise ValueError("duplicate feature names in feature set")
        self.topological_order()  # raises on unknown inputs or cycles
        return self

    @property
    def version_id(self) -> str:
        return f"{self.name}@v{self.version}"

    def feature(self, name: str) -> FeatureDef:
        for f in self.features:
            if f.name == name:
                return f
        raise KeyError(name)

    @property
    def feature_names(self) -> tuple[str, ...]:
        return tuple(f.name for f in self.features)

    def max_window_seconds(self) -> int:
        return max((f.window_seconds() for f in self.features), default=0)

    def topological_order(self) -> list[str]:
        by_name = {f.name: f for f in self.features}
        state: dict[str, int] = {}
        order: list[str] = []

        def visit(n: str, stack: tuple[str, ...]) -> None:
            if n not in by_name:
                raise ValueError(f"feature {stack[-1]} depends on unknown feature {n}")
            if state.get(n) == 2:
                return
            if state.get(n) == 1:
                raise ValueError(f"dependency cycle: {' -> '.join((*stack, n))}")
            state[n] = 1
            for dep in by_name[n].inputs or ():
                visit(dep, (*stack, n))
            state[n] = 2
            order.append(n)

        for f in self.features:
            visit(f.name, ())
        return order

    def semantic_content(self, source_fingerprint: str) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "entity": self.entity,
            "source": self.source,
            "source_schema_version": self.source_schema_version,
            "source_fingerprint": source_fingerprint,
            "ttl": self.ttl,
            "window_upper": self.window_upper,
            "transform_version": TRANSFORM_VERSION,
            "features": [f.semantic_content() for f in self.features],
        }

    def fingerprint(self, source_fingerprint: str) -> str:
        return content_digest(self.semantic_content(source_fingerprint))


def _value_ok(dtype: str, value: object) -> bool:
    if dtype == "string":
        return isinstance(value, str)
    if dtype == "bool":
        return isinstance(value, bool)
    if dtype == "int64":
        return isinstance(value, int) and not isinstance(value, bool)
    if dtype == "float64":
        return isinstance(value, int | float) and not isinstance(value, bool)
    return False


def output_dtype(fs: FeatureSetDef, feat: FeatureDef, schema: SourceSchema) -> str:
    """The value type a transform produces, given the source field type."""
    t = feat.transform
    if t in ("count", "distinct_count"):
        return "int64"
    if t in ("mean", "recency", "ratio"):
        return "float64"
    assert feat.field is not None
    ftype = schema.field(feat.field).dtype
    if t == "sum":
        return ftype
    return ftype  # min/max/latest keep the field type


def validate_against_source(fs: FeatureSetDef, schema: SourceSchema) -> list[str]:
    """Return a list of problems (empty if the feature set is valid for the source)."""
    problems: list[str] = []
    if schema.source_id != fs.source:
        problems.append(f"source mismatch: {schema.source_id} != {fs.source}")
    if schema.entity.name != fs.entity:
        problems.append(f"entity mismatch: source entity {schema.entity.name} != {fs.entity}")
    if schema.schema_version != fs.source_schema_version:
        problems.append("source schema version mismatch")
    fields = {f.name: f for f in schema.fields}
    keys = set(schema.entity.key_names)
    for feat in fs.features:
        before = len(problems)
        if feat.name in keys or feat.name in fields:
            problems.append(f"{feat.name}: collides with a source column name")
        if feat.field is not None:
            if feat.field not in fields:
                problems.append(f"{feat.name}: unknown source field {feat.field}")
                continue
            ftype = fields[feat.field].dtype
            if feat.transform in ("sum", "mean", "min", "max") and ftype not in NUMERIC:
                problems.append(f"{feat.name}: {feat.transform} needs a numeric field")
        for flt in feat.filters:
            if flt.field not in fields:
                problems.append(f"{feat.name}: filter on unknown field {flt.field}")
                continue
            spec = fields[flt.field]
            values: tuple[object, ...] = ()
            if flt.op == "in":
                assert isinstance(flt.value, tuple)
                values = flt.value
            elif flt.op not in ("is_null", "not_null"):
                values = (flt.value,)
            for v in values:
                if not _value_ok(spec.dtype, v):
                    problems.append(f"{feat.name}: filter value {v!r} not a {spec.dtype}")
                elif spec.categories is not None and v not in spec.categories:
                    problems.append(f"{feat.name}: {v!r} is not a declared category of {spec.name}")
            if flt.op in ("gt", "ge", "lt", "le") and spec.dtype not in NUMERIC:
                problems.append(f"{feat.name}: ordering filter on non-numeric field")
        if feat.transform == "ratio":
            assert feat.inputs is not None
            for inp in feat.inputs:
                try:
                    dep = fs.feature(inp)
                except KeyError:
                    continue
                if dep.dtype not in NUMERIC:
                    problems.append(f"{feat.name}: ratio input {inp} is not numeric")
        if len(problems) == before:
            want = output_dtype(fs, feat, schema)
            if want != feat.dtype:
                problems.append(f"{feat.name}: declared dtype {feat.dtype} but produces {want}")
        if feat.missing.policy == "default" and not _value_ok(feat.dtype, feat.missing.value):
            problems.append(f"{feat.name}: default value does not match dtype {feat.dtype}")
    return problems


def require_valid(fs: FeatureSetDef, schema: SourceSchema) -> None:
    problems = validate_against_source(fs, schema)
    if problems:
        raise InvalidInputError(
            f"feature set {fs.version_id} is invalid", details={"problems": problems}
        )


def diff_feature_sets(old: FeatureSetDef, new: FeatureSetDef) -> list[dict[str, Any]]:
    changes: list[dict[str, Any]] = []
    o = {f.name: f for f in old.features}
    n = {f.name: f for f in new.features}
    for name in sorted(set(o) | set(n)):
        if name not in n:
            changes.append({"feature": name, "change": "removed"})
        elif name not in o:
            changes.append({"feature": name, "change": "added"})
        elif o[name].dtype != n[name].dtype:
            changes.append(
                {
                    "feature": name,
                    "change": "dtype_changed",
                    "from": o[name].dtype,
                    "to": n[name].dtype,
                }
            )
        elif o[name].semantic_content() != n[name].semantic_content():
            a, b = o[name].semantic_content(), n[name].semantic_content()
            keys = sorted(k for k in a if a.get(k) != b.get(k))
            changes.append({"feature": name, "change": "semantics_changed", "fields": keys})
    for attr in ("ttl", "window_upper", "source", "entity", "source_schema_version"):
        if getattr(old, attr) != getattr(new, attr):
            changes.append(
                {
                    "feature": "*",
                    "change": f"{attr}_changed",
                    "from": getattr(old, attr),
                    "to": getattr(new, attr),
                }
            )
    return changes


def classify_changes(changes: list[dict[str, Any]]) -> str:
    kinds = {c["change"] for c in changes}
    if not kinds:
        return "identical"
    if kinds & {"removed", "dtype_changed", "entity_changed", "source_changed"}:
        return "breaking"
    if kinds - {"added"}:
        return "semantic"
    return "additive"
