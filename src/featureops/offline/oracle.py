"""Reference oracle: straightforward Python implementation of the temporal
semantics in ``docs/temporal-semantics.md``.

It deliberately shares no code with the SQL compiler: it works on plain
lists of dicts, loops over every observation and every event, and re-derives
visibility, windows, filters, transforms and missing policies from the
feature definition. It is slow (O(observations x events of the entity)) and
meant for small fixtures, audits and sample re-checks.
"""

from __future__ import annotations

import datetime as dt
from collections import defaultdict
from typing import Any

from featureops.contracts.features import FeatureDef, FeatureSetDef, Filter

UNIT_SECONDS = {"s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0}


def _passes(flt: Filter, row: dict[str, Any]) -> bool:
    value = row.get(flt.field)
    if flt.op == "is_null":
        return value is None
    if flt.op == "not_null":
        return value is not None
    if value is None:
        return False  # SQL three-valued logic: comparisons with NULL are not true
    target = flt.value
    if flt.op == "eq":
        return bool(value == target)
    if flt.op == "ne":
        return bool(value != target)
    if flt.op == "in":
        assert isinstance(target, tuple)
        return value in target
    assert target is not None and not isinstance(target, tuple)
    if flt.op == "gt":
        return bool(value > target)
    if flt.op == "ge":
        return bool(value >= target)
    if flt.op == "lt":
        return bool(value < target)
    if flt.op == "le":
        return bool(value <= target)
    raise AssertionError(flt.op)


def _visible_events(
    events: list[dict[str, Any]], cutoff: dt.datetime, mode: str
) -> list[dict[str, Any]]:
    """Pick, per logical event_id, the highest revision known at ``cutoff``."""
    best: dict[str, dict[str, Any]] = {}
    for e in events:
        if mode == "as_known" and not e["available_at"] <= cutoff:
            continue
        cur = best.get(e["event_id"])
        if cur is None or e["revision"] > cur["revision"]:
            best[e["event_id"]] = e
    return list(best.values())


def _compute(feat: FeatureDef, selected: list[dict[str, Any]], t: dt.datetime) -> Any:
    kind = feat.transform
    if kind == "count":
        return len(selected)
    values = [e.get(feat.field) for e in selected] if feat.field else []
    non_null = [v for v in values if v is not None]
    if kind == "distinct_count":
        return len(set(non_null))
    if kind == "sum":
        total = 0.0 if feat.dtype == "float64" else 0
        for v in non_null:
            total += v
        return total
    if kind == "mean":
        return (sum(non_null) / len(non_null)) if non_null else None
    if kind == "min":
        return min(non_null) if non_null else None
    if kind == "max":
        return max(non_null) if non_null else None
    if kind == "latest":
        assert feat.field is not None
        fld = feat.field
        with_value = [e for e in selected if e.get(fld) is not None]
        if not with_value:
            return None
        latest = with_value[0]
        for e in with_value[1:]:
            if (e["event_time"], e["event_id"]) > (latest["event_time"], latest["event_id"]):
                latest = e
        return latest[fld]
    if kind == "recency":
        if not selected:
            return None
        last = max(e["event_time"] for e in selected)
        return (t - last).total_seconds() / UNIT_SECONDS[feat.unit]
    raise AssertionError(kind)


def oracle_features(
    events: list[dict[str, Any]],
    observations: list[dict[str, Any]],
    fs: FeatureSetDef,
    key_names: tuple[str, ...],
    mode: str = "as_known",
) -> list[dict[str, Any]]:
    """Compute features (and provenance) for each observation, in input order."""
    by_entity: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for e in events:
        by_entity[tuple(e[k] for k in key_names)].append(e)
    max_window = max(
        (dt.timedelta(seconds=f.window_seconds()) for f in fs.features if f.window),
        default=dt.timedelta(0),
    )
    out = []
    for o in observations:
        t: dt.datetime = o["prediction_time"]
        k: dt.datetime = o.get("cutoff_time") or t
        visible = _visible_events(by_entity.get(tuple(o[kn] for kn in key_names), []), k, mode)
        if fs.window_upper == "inclusive":
            bounded = [e for e in visible if e["event_time"] <= t]
        else:
            bounded = [e for e in visible if e["event_time"] < t]
        row: dict[str, Any] = {"observation_id": o["observation_id"]}
        values: dict[str, Any] = {}
        for name in fs.topological_order():
            feat = fs.feature(name)
            if feat.transform == "ratio":
                assert feat.inputs is not None
                num, den = values[feat.inputs[0]], values[feat.inputs[1]]
                value: Any
                if num is None or den is None:
                    value = None
                elif den == 0:
                    value = None if feat.zero_denominator == "null" else 0.0
                else:
                    value = float(num) / float(den)
            else:
                lower = t - dt.timedelta(seconds=feat.window_seconds())
                selected = [
                    e
                    for e in bounded
                    if e["event_time"] > lower and all(_passes(f, e) for f in feat.filters)
                ]
                value = _compute(feat, selected, t)
            if value is None and feat.missing.policy == "default":
                value = feat.missing.value
            if value is not None and feat.dtype == "float64":
                value = float(value)
            values[name] = value
        row.update(values)
        in_max = [e for e in bounded if e["event_time"] > t - max_window]
        prov_latest = None
        for e in in_max:
            if prov_latest is None or (e["event_time"], e["event_id"]) > (
                prov_latest["event_time"],
                prov_latest["event_id"],
            ):
                prov_latest = e
        row[f"_{fs.name}__n_events"] = len(in_max)
        row[f"_{fs.name}__latest_event_id"] = prov_latest["event_id"] if prov_latest else None
        row[f"_{fs.name}__latest_event_time"] = (
            max(e["event_time"] for e in in_max) if in_max else None
        )
        row[f"_{fs.name}__max_available_at"] = (
            max(e["available_at"] for e in in_max) if in_max else None
        )
        out.append(row)
    return out


def values_equal(a: Any, b: Any, rel: float = 1e-9, abs_tol: float = 1e-9) -> bool:
    """Equality with explicit floating tolerance (no bitwise-equality claim)."""
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, float) or isinstance(b, float):
        fa, fb = float(a), float(b)
        return abs(fa - fb) <= max(abs_tol, rel * max(abs(fa), abs(fb)))
    return bool(a == b)
