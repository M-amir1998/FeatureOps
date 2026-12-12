"""Training dataset leakage audit.

Checks (each recorded with counts):

* provenance: no contributing event after prediction time, none unavailable
  at the cutoff (``featureops.offline.audit``);
* target isolation: no label-derived column among features;
* label eligibility: every label available by the training cutoff;
* split integrity: no observation id in two splits; embargo gaps respected;
* oracle re-check: a seeded random sample of rows is recomputed with the
  independent Python oracle and must match.
"""

from __future__ import annotations

import datetime as dt
import random
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc

from featureops.offline.audit import audit_point_in_time
from featureops.offline.duck import duck, quote_ident
from featureops.offline.historical import HistoricalRetriever
from featureops.offline.oracle import oracle_features, values_equal
from featureops.registry.features import RegisteredFeatureSet
from featureops.timeutil import parse_duration

FORBIDDEN_FEATURE_TOKENS = ("label", "target", "outcome")


def oracle_recheck(
    table: pa.Table,
    reg: RegisteredFeatureSet,
    retriever: HistoricalRetriever,
    snapshot_id: str,
    sample: int,
    seed: int,
) -> dict[str, Any]:
    fs = reg.definition
    n = table.num_rows
    if n == 0 or sample <= 0:
        return {"checked_rows": 0, "mismatches": 0, "passed": True}
    idx = sorted(random.Random(seed).sample(range(n), min(sample, n)))
    rows = table.take(pa.array(idx, pa.int64())).to_pylist()
    schema = retriever.snapshots.get_schema(fs.source, fs.source_schema_version)
    keys = schema.entity.key_names
    snap = retriever.snapshots.get_snapshot(snapshot_id)
    files = [str(p) for p in retriever.snapshots.file_paths(snap)]
    entity_rows = pa.table({k: pa.array(sorted({r[k] for r in rows})) for k in keys})
    with duck(retriever.duck_settings, retriever.snapshots.ws.tmp_dir) as con:
        con.register("sample_entities", entity_rows)
        join = " AND ".join(f"e.{quote_ident(k)} = s.{quote_ident(k)}" for k in keys)
        events = (
            con.sql(
                f"SELECT e.* FROM read_parquet($files) e JOIN sample_entities s ON {join}",
                params={"files": files},
            )
            .to_arrow_table()
            .to_pylist()
        )
    expected = oracle_features(events, rows, fs, keys, mode="as_known")
    mismatches = []
    for got, exp in zip(rows, expected, strict=True):
        for name in fs.feature_names:
            if not values_equal(got[name], exp[name]):
                mismatches.append(
                    {
                        "observation_id": got["observation_id"],
                        "feature": name,
                        "dataset": got[name],
                        "oracle": exp[name],
                    }
                )
    return {
        "checked_rows": len(rows),
        "mismatches": len(mismatches),
        "examples": mismatches[:10],
        "passed": not mismatches,
    }


def leakage_audit(
    table: pa.Table,
    reg: RegisteredFeatureSet,
    retriever: HistoricalRetriever,
    snapshot_id: str,
    training_cutoff: dt.datetime,
    split_policy: Any,
    *,
    sample: int = 200,
    seed: int = 0,
) -> dict[str, Any]:
    fs = reg.definition
    prov = audit_point_in_time(table, [fs.name])
    target_cols = [
        f for f in fs.feature_names if any(tok in f.lower() for tok in FORBIDDEN_FEATURE_TOKENS)
    ]
    late_labels = int(
        pc.sum(
            pc.cast(
                pc.greater(
                    table.column("label_available_at"),
                    pa.scalar(training_cutoff, table.schema.field("label_available_at").type),
                ),
                pa.int64(),
            )
        ).as_py()
        or 0
    )
    ids_by_split: dict[str, set[str]] = {}
    times: dict[str, list[dt.datetime]] = {}
    for oid, split, t in zip(
        table.column("observation_id").to_pylist(),
        table.column("split").to_pylist(),
        table.column("prediction_time").to_pylist(),
        strict=True,
    ):
        ids_by_split.setdefault(split, set()).add(oid)
        times.setdefault(split, []).append(t)
    overlap = sum(
        len(ids_by_split.get(a, set()) & ids_by_split.get(b, set()))
        for a, b in (("train", "validation"), ("train", "test"), ("validation", "test"))
    )
    gap = parse_duration(split_policy.embargo)
    gaps_ok = True
    gap_detail = {}
    for a, b in (("train", "validation"), ("validation", "test")):
        if times.get(a) and times.get(b):
            g = min(times[b]) - max(times[a])
            gap_detail[f"{a}->{b}_hours"] = g.total_seconds() / 3600
            gaps_ok = gaps_ok and g >= gap
    recheck = oracle_recheck(table, reg, retriever, snapshot_id, sample, seed)
    checks = {
        "provenance": prov,
        "target_columns_in_features": target_cols,
        "labels_after_training_cutoff": late_labels,
        "observation_id_overlap": overlap,
        "embargo_respected": gaps_ok,
        "split_gaps": gap_detail,
        "oracle_recheck": recheck,
    }
    passed = (
        prov["passed"]
        and not target_cols
        and late_labels == 0
        and overlap == 0
        and gaps_ok
        and recheck["passed"]
    )
    return {"passed": passed, **checks}
