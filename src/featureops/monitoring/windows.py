"""Load feature windows for monitoring (reference and current)."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import pyarrow as pa
import pyarrow.parquet as pq

from featureops.errors import InvalidInputError

if TYPE_CHECKING:
    from featureops.platform import Platform


@dataclass
class Window:
    kind: str  # generation | backfill | dataset
    id: str
    feature_set: str
    fingerprint: str
    table: pa.Table
    detail: dict[str, Any]


def generation_window(p: Platform, generation_id: str) -> Window:
    """All rows of an online generation (one per entity at its ``as_of``)."""
    gen = p.online.get_generation(generation_id)
    names = list(gen.manifest["feature_names"])
    conn = sqlite3.connect(p.online.path)
    try:
        rows = conn.execute(
            "SELECT entity_key, payload FROM feature_rows WHERE generation_id=? "
            "ORDER BY entity_key",
            (generation_id,),
        ).fetchall()
    finally:
        conn.close()
    cols: dict[str, list[Any]] = {n: [] for n in names}
    keys = []
    for key, payload in rows:
        keys.append(key)
        vals = json.loads(payload)["v"]
        for n, v in zip(names, vals, strict=True):
            cols[n].append(v)
    table = pa.table({"entity_key": pa.array(keys, pa.string()), **cols})
    return Window(
        "generation",
        generation_id,
        gen.feature_set_version,
        gen.fingerprint,
        table,
        {
            "as_of": gen.as_of,
            "snapshot_id": gen.manifest.get("snapshot_id"),
            "source_watermark": gen.manifest.get("source_watermark"),
            "rows": table.num_rows,
        },
    )


def dataset_window(p: Platform, dataset_id: str, split: str) -> Window:
    from featureops.training.dataset import load_dataset

    if split not in ("train", "validation", "test", "all"):
        raise InvalidInputError("split must be train, validation, test or all")
    ds = load_dataset(p.ws, p.registry, dataset_id)
    table = ds.table if split == "all" else ds.split(split)
    times = table.column("prediction_time").to_pylist()
    return Window(
        "dataset",
        dataset_id,
        str(ds.manifest["feature_set"]),
        str(ds.manifest["fingerprint"]),
        table,
        {
            "split": split,
            "rows": table.num_rows,
            "min_prediction_time": min(times).isoformat() if times else None,
            "max_prediction_time": max(times).isoformat() if times else None,
            "snapshot_id": ds.manifest["snapshot_id"],
        },
    )


def backfill_window(p: Platform, backfill_id: str) -> Window:
    obj = p.registry.get_object("backfill", backfill_id)
    m = obj.manifest
    tables = [pq.read_table(p.ws.resolve(str(c["path"]))) for c in m["chunks"]]
    table = pa.concat_tables(tables, promote_options="permissive")
    return Window(
        "backfill",
        backfill_id,
        str(m["feature_set"]),
        str(m["fingerprint"]),
        table,
        {
            "mode": m["mode"],
            "start": m["start"],
            "end": m["end"],
            "rows": table.num_rows,
            "snapshot_id": m["snapshot_id"],
        },
    )
