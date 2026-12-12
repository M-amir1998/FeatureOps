"""Frozen reference profiles and drift statistics.

A *reference profile* summarizes feature distributions of a reference window
(by default a split of a training dataset) and freezes the binning:

* numeric features: up to ``bins`` quantile bins over non-null values; edges
  are observed values (inverted-CDF quantiles), deduplicated, so discrete
  features (counts) get one bin per distinct low value instead of empty or
  fractional bins; bin ``i`` is ``(edge[i-1], edge[i]]``;
* categorical (string/bool) features: the ``max_categories`` most frequent
  categories plus ``__other__``;
* the null rate of every feature.

Current windows are always binned with the *reference's* frozen edges.

Statistics:

* PSI = sum((a - e) * ln(a / e)) over bins, proportions floored at
  ``EPS`` so empty bins stay finite;
* TVD = 0.5 * sum(|p - q|) and Jensen-Shannon divergence (base 2) for
  categorical features;
* missingness drift = |null_rate(current) - null_rate(reference)|.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pyarrow as pa

EPS = 1e-4
OTHER = "__other__"
PROFILE_VERSION = "1"


def _kind(dtype: str) -> str:
    return "categorical" if dtype in ("string", "bool") else "numeric"


def _numeric_values(col: pa.ChunkedArray | pa.Array) -> tuple[np.ndarray, int]:
    vals = col.to_pylist()
    arr = np.array([float(v) for v in vals if v is not None], dtype=np.float64)
    return arr, len(vals) - arr.size


def _categorical_values(col: pa.ChunkedArray | pa.Array) -> tuple[list[str], int]:
    vals = col.to_pylist()
    present = [str(v) for v in vals if v is not None]
    return present, len(vals) - len(present)


def quantile_edges(values: np.ndarray, bins: int) -> list[float]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return []
    # inverted_cdf: edges are observed values, so discrete features bin cleanly
    qs = np.quantile(finite, np.linspace(0, 1, bins + 1)[1:-1], method="inverted_cdf")
    return sorted({float(q) for q in qs})


def bin_proportions(values: np.ndarray, edges: Sequence[float]) -> list[float]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return [0.0] * (len(edges) + 1)
    idx = np.searchsorted(np.asarray(edges, dtype=np.float64), finite, side="left")
    counts = np.bincount(idx, minlength=len(edges) + 1)
    return [float(c) / finite.size for c in counts]


def category_proportions(values: Sequence[str], categories: Sequence[str]) -> dict[str, float]:
    known = set(categories)
    counts: Counter[str] = Counter(v if v in known else OTHER for v in values)
    total = len(values)
    out = {c: (counts.get(c, 0) / total if total else 0.0) for c in categories}
    out[OTHER] = counts.get(OTHER, 0) / total if total else 0.0
    return out


def psi(expected: Sequence[float], actual: Sequence[float]) -> float:
    total = 0.0
    for e, a in zip(expected, actual, strict=True):
        e2, a2 = max(e, EPS), max(a, EPS)
        total += (a2 - e2) * math.log(a2 / e2)
    return total


def tvd(p: Mapping[str, float], q: Mapping[str, float]) -> float:
    keys = set(p) | set(q)
    return 0.5 * sum(abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in keys)


def js_divergence(p: Mapping[str, float], q: Mapping[str, float]) -> float:
    keys = sorted(set(p) | set(q))
    total = 0.0
    for k in keys:
        pk, qk = p.get(k, 0.0), q.get(k, 0.0)
        m = 0.5 * (pk + qk)
        if pk > 0:
            total += 0.5 * pk * math.log2(pk / m)
        if qk > 0:
            total += 0.5 * qk * math.log2(qk / m)
    return total


def _summary(values: np.ndarray) -> dict[str, float | None]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return {"mean": None, "std": None, "min": None, "max": None}
    return {
        "mean": float(finite.mean()),
        "std": float(finite.std()),
        "min": float(finite.min()),
        "max": float(finite.max()),
    }


def build_profile(
    table: pa.Table,
    features: Sequence[Mapping[str, str]],
    *,
    bins: int = 10,
    max_categories: int = 20,
) -> dict[str, Any]:
    """Profile ``table`` and freeze binning (reference window)."""
    out: dict[str, Any] = {}
    for f in features:
        name, dtype = f["name"], f["dtype"]
        col = table.column(name)
        n = table.num_rows
        if _kind(dtype) == "numeric":
            vals, nulls = _numeric_values(col)
            edges = quantile_edges(vals, bins)
            out[name] = {
                "dtype": dtype,
                "kind": "numeric",
                "n": n,
                "null_rate": nulls / n if n else 0.0,
                "non_finite": int((~np.isfinite(vals)).sum()),
                "edges": edges,
                "proportions": bin_proportions(vals, edges),
                **_summary(vals),
            }
        else:
            cats, nulls = _categorical_values(col)
            top = [c for c, _ in sorted(Counter(cats).items(), key=lambda kv: (-kv[1], kv[0]))]
            top = top[:max_categories]
            out[name] = {
                "dtype": dtype,
                "kind": "categorical",
                "n": n,
                "null_rate": nulls / n if n else 0.0,
                "categories": top,
                "proportions": category_proportions(cats, top),
            }
    return out


def compare_feature(ref: Mapping[str, Any], col: pa.ChunkedArray | pa.Array) -> dict[str, Any]:
    """Statistics of a current-window column against a frozen reference entry."""
    n = len(col)
    if ref["kind"] == "numeric":
        vals, nulls = _numeric_values(col)
        props = bin_proportions(vals, ref["edges"])
        return {
            "kind": "numeric",
            "n": n,
            "n_non_null": int(vals.size),
            "null_rate": nulls / n if n else 0.0,
            "non_finite": int((~np.isfinite(vals)).sum()),
            "proportions": props,
            "psi": psi(ref["proportions"], props),
            **_summary(vals),
        }
    cats, nulls = _categorical_values(col)
    props_c = category_proportions(cats, ref["categories"])
    return {
        "kind": "categorical",
        "n": n,
        "n_non_null": len(cats),
        "null_rate": nulls / n if n else 0.0,
        "proportions": props_c,
        "tvd": tvd(ref["proportions"], props_c),
        "js": js_divergence(ref["proportions"], props_c),
    }
