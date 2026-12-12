"""Chunked, resumable historical backfills (offline only).

A backfill evaluates a feature set at a series of ``as_of`` time points over
the same entity spine the materializer would use (one observation per known
entity, ``prediction_time = cutoff_time = as_of``) and writes one Parquet file
per chunk of time points under ``backfills/<backfill_id>/``.

* Explicit cutoff mode: ``as_known`` (what was knowable at each point) or
  ``as_revised`` (corrections applied retroactively; analysis only).
* The snapshot is pinned when the backfill is planned; the last time point
  may not exceed the snapshot's availability watermark.
* Each chunk is a pipeline task with a deterministic key. Files are written
  to a temporary name and atomically renamed; a chunk counts as done only
  when its recorded checksum matches the file on disk, so a resume after a
  crash recomputes exactly the missing or partial chunks.
* Backfills never touch the online store or its current-generation pointer.
"""

from __future__ import annotations

import datetime as dt
import secrets
import shutil
from functools import partial
from typing import TYPE_CHECKING, Any

import pyarrow as pa
import pyarrow.parquet as pq

from featureops.errors import InvalidInputError, NotFoundError
from featureops.failpoints import maybe_fail
from featureops.fsutil import atomic_replace, ensure_free_space
from featureops.hashing import canonical_json, file_sha256, short_id
from featureops.offline.historical import CutoffPolicy
from featureops.pipelines.definitions import registered_feature_set
from featureops.pipelines.runner import PipelineSpec, Task, TaskContext
from featureops.timeutil import ensure_utc, iso, parse_duration, parse_utc

if TYPE_CHECKING:
    from featureops.platform import Platform

MAX_POINTS = 2_000
BACKFILL_KIND = "backfill"


def time_points(start: dt.datetime, end: dt.datetime, step: dt.timedelta) -> list[dt.datetime]:
    if step <= dt.timedelta(0):
        raise InvalidInputError("step must be positive")
    if end < start:
        raise InvalidInputError("end precedes start")
    n = int((end - start) / step) + 1
    if n > MAX_POINTS:
        raise InvalidInputError(f"backfill has {n} time points; the limit is {MAX_POINTS}")
    return [start + i * step for i in range(n)]


def backfill_params(
    p: Platform,
    feature_set: str,
    start: dt.datetime,
    end: dt.datetime,
    *,
    step: str = "1d",
    mode: str = "as_known",
    chunk_points: int = 7,
    snapshot_id: str | None = None,
) -> dict[str, Any]:
    if mode not in ("as_known", "as_revised"):
        raise InvalidInputError("mode must be as_known or as_revised")
    if not 1 <= chunk_points <= 366:
        raise InvalidInputError("chunk_points must be in [1, 366]")
    start, end = ensure_utc(start), ensure_utc(end)
    time_points(start, end, parse_duration(step))  # validates
    reg = p.features.get(feature_set)
    snap_id = snapshot_id or p.snapshots.head(reg.definition.source)
    if snap_id is None:
        raise NotFoundError(f"source {reg.definition.source} has no snapshot")
    snap = p.snapshots.get_snapshot(snap_id)
    if end > snap.watermark:
        raise InvalidInputError(
            "backfill end is beyond the snapshot's availability watermark",
            details={
                "reason": "cutoff_beyond_watermark",
                "end": iso(end),
                "availability_watermark": iso(snap.watermark),
            },
        )
    return {
        "feature_set": feature_set,
        "fingerprint": reg.fingerprint,
        "snapshot_id": snap_id,
        "start": iso(start),
        "end": iso(end),
        "step": step,
        "mode": mode,
        "chunk_points": int(chunk_points),
    }


def backfill_id(params: dict[str, Any]) -> str:
    return short_id("bf", params)


def _points(params: dict[str, Any]) -> list[dt.datetime]:
    return time_points(
        parse_utc(params["start"], field="start"),
        parse_utc(params["end"], field="end"),
        parse_duration(params["step"]),
    )


def chunks(params: dict[str, Any]) -> list[list[dt.datetime]]:
    pts = _points(params)
    size = int(params["chunk_points"])
    return [pts[i : i + size] for i in range(0, len(pts), size)]


def _run_chunk(ctx: TaskContext, *, index: int, points: list[str]) -> dict[str, Any]:
    p = ctx.platform
    reg = registered_feature_set(p, ctx.params)
    fs = reg.definition
    snap_id = ctx.params["snapshot_id"]
    tables: list[pa.Table] = []
    for raw in points:
        t = parse_utc(raw, field="as_of")
        obs = p.materializer.entity_observations(reg, snap_id, t)
        res = p.retriever.get_historical_features(
            obs, reg, {fs.source: snap_id}, CutoffPolicy(ctx.params["mode"]), validated=True
        )
        tables.append(res.table)
    table = pa.concat_tables(tables, promote_options="permissive")
    out_dir = p.ws.backfills_dir / backfill_id(ctx.params)
    out_dir.mkdir(parents=True, exist_ok=True)
    final = out_dir / f"chunk-{index:04d}.parquet"
    tmp = out_dir / f".chunk-{index:04d}.{secrets.token_hex(4)}.tmp"
    ensure_free_space(out_dir, table.nbytes)
    pq.write_table(table, tmp, compression="zstd")
    maybe_fail("backfill.chunk_written")
    atomic_replace(tmp, final)
    return {
        "index": index,
        "path": p.ws.rel(final),
        "sha256": file_sha256(final),
        "rows": table.num_rows,
        "points": points,
    }


def _chunk_ok(p: Platform, out: dict[str, Any]) -> bool:
    path = p.ws.resolve(str(out.get("path", "")))
    return path.is_file() and file_sha256(path) == out.get("sha256")


def _finalize(ctx: TaskContext) -> dict[str, Any]:
    p = ctx.platform
    bf_id = backfill_id(ctx.params)
    parts = sorted(ctx.upstream.values(), key=lambda o: int(o["index"]))
    manifest = {
        "backfill_id": bf_id,
        **ctx.params,
        "chunks": parts,
        "rows": sum(int(o["rows"]) for o in parts),
        "points": sum(len(o["points"]) for o in parts),
        "online_store_touched": False,
        "synthetic_data": True,
    }
    out_dir = p.ws.backfills_dir / bf_id
    for stale in out_dir.glob(".chunk-*.tmp"):  # partial files from interrupted attempts
        stale.unlink()
    (out_dir / "manifest.json").write_text(canonical_json(manifest), encoding="utf-8")
    with p.registry.tx() as tx:
        if tx.put_object(BACKFILL_KIND, bf_id, manifest, name=ctx.params["feature_set"]):
            tx.audit("backfill.complete", bf_id, {"rows": manifest["rows"]})
    return {"backfill_id": bf_id, "rows": manifest["rows"], "chunks": len(parts)}


def build_backfill(params: dict[str, Any]) -> PipelineSpec:
    tasks: list[Task] = []
    for i, pts in enumerate(chunks(params)):
        raw = [iso(t) for t in pts]
        tasks.append(
            Task(
                f"chunk_{i:04d}",
                partial(_run_chunk, index=i, points=raw),
                inputs={
                    "feature_set": params["feature_set"],
                    "fingerprint": params["fingerprint"],
                    "snapshot_id": params["snapshot_id"],
                    "mode": params["mode"],
                    "points": raw,
                    "index": i,
                    "backfill_id": backfill_id(params),
                },
                verify=_chunk_ok,
            )
        )
    tasks.append(Task("finalize", _finalize, deps=tuple(t.name for t in tasks)))
    return PipelineSpec("backfill", 1, params, tuple(tasks))


def plan(p: Platform, params: dict[str, Any]) -> dict[str, Any]:
    """Dry run: sizes and estimates; executes nothing and writes nothing."""
    from featureops.pipelines.runner import PipelineRunner

    reg = registered_feature_set(p, params)
    pts = _points(params)
    last = p.materializer.entity_universe(reg, params["snapshot_id"], pts[-1]).num_rows
    n_features = len(reg.definition.features)
    rows_upper = last * len(pts)
    # rough uncompressed estimate: 8 bytes per value + spine (~64 bytes per row)
    est_bytes = rows_upper * (8 * n_features + 64)
    spec = build_backfill(params)
    run_id = spec.run_id()
    done: list[str] = []
    try:
        report = PipelineRunner(p).status(run_id)
        done = [t.task for t in report.tasks if t.status == "succeeded"]
    except NotFoundError:
        pass
    free = shutil.disk_usage(p.ws.root).free
    return {
        "dry_run": True,
        "run_id": run_id,
        "backfill_id": backfill_id(params),
        "params": params,
        "time_points": len(pts),
        "chunks": len(spec.tasks) - 1,
        "entities_at_end": last,
        "rows_upper_bound": rows_upper,
        "estimated_uncompressed_bytes": est_bytes,
        "estimate_note": "upper bound: entity count at the last time point x time points",
        "completed_tasks": done,
        "free_disk_bytes": free,
        "disk_warning": free / 2**30 < p.cfg.limits.min_free_disk_gib,
        "online_store_touched": False,
    }
