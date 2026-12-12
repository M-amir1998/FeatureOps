"""Immutable source snapshots built from validated ingestion batches.

Protocol (single writer, holds the workspace lock):

1. validate the raw batch (reason-coded quarantine for bad rows);
2. compare against the current head snapshot: identical retries are skipped,
   same ``(event_id, revision)`` with different content is a conflict;
3. write new rows to a unique staging directory as month-partitioned Parquet;
4. move the staging directory to ``sources/<source>/segments/<segment_id>``;
5. commit segment + snapshot manifests and move the source head pointer in
   one registry transaction (compare-and-set on the previous head).

A crash before step 5 leaves only unreferenced files, which readers never see
because they read paths listed in committed manifests (never by globbing).

Snapshot identity is an order-independent set fingerprint over the content
hashes of all event revisions, so the same set of events yields the same
snapshot id regardless of how it was batched or when it was ingested.

Availability watermark: every snapshot records ``availability_watermark`` W,
the producer's claim that all events with ``available_at <= W`` are contained
in this snapshot (declared per batch, or inferred as the batch's maximum
``available_at`` when not declared). It is monotonic across snapshots and is
run metadata, not identity. Point-in-time reads at a cutoff ``<= W`` are
reproducible against any later snapshot unless late rows arrive; rows whose
``available_at`` is at or before the parent watermark are counted as
``late_rows`` (a watermark violation). Materialization and dataset builds
refuse cutoffs beyond W.
"""

from __future__ import annotations

import datetime as dt
import secrets
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from featureops.config import DuckDBSettings
from featureops.contracts.events import QUARANTINE_SAMPLE, validate_events
from featureops.contracts.schema import SourceSchema
from featureops.errors import ConflictError, IntegrityError, InvalidInputError, NotFoundError
from featureops.failpoints import maybe_fail
from featureops.fsutil import atomic_replace, ensure_free_space
from featureops.hashing import file_sha256, short_id
from featureops.locking import WriterLock
from featureops.offline.duck import duck
from featureops.paths import Workspace
from featureops.registry.store import Registry
from featureops.timeutil import Clock, SystemClock, ensure_utc, iso, parse_utc

SET_HASH_MOD = 2**128


def set_fingerprint(hashes: list[str]) -> str:
    """Order-independent fingerprint of a set of unique content hashes."""
    total = 0
    for h in hashes:
        total = (total + int(h, 16)) % SET_HASH_MOD
    return f"{total:032x}"


def combine_fingerprints(parts: list[str]) -> str:
    return set_fingerprint(parts)


@dataclass(frozen=True)
class SnapshotFile:
    path: str
    sha256: str
    rows: int
    min_event_time: str
    max_event_time: str
    min_available_at: str
    max_available_at: str


@dataclass(frozen=True)
class Snapshot:
    snapshot_id: str
    source_id: str
    manifest: dict[str, Any]

    @property
    def files(self) -> list[SnapshotFile]:
        return [SnapshotFile(**f) for seg in self.manifest["segments"] for f in seg["files"]]

    @property
    def row_count(self) -> int:
        return int(self.manifest["row_count"])

    @property
    def watermark(self) -> dt.datetime:
        """All events with ``available_at <= watermark`` are in this snapshot."""
        raw = self.manifest.get("availability_watermark") or self.manifest["max_available_at"]
        return parse_utc(str(raw), field="availability_watermark")


@dataclass
class IngestReport:
    source_id: str
    status: str  # published | no_change
    snapshot_id: str | None
    parent_snapshot_id: str | None
    segment_id: str | None
    received: int
    new_rows: int
    identical_existing: int
    duplicates_in_batch: int
    rejected: int
    reason_counts: dict[str, int] = field(default_factory=dict)
    quarantine_path: str | None = None
    rejected_sample: list[dict[str, Any]] = field(default_factory=list)
    availability_watermark: str | None = None
    watermark_source: str | None = None
    late_rows: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _head_name(source_id: str) -> str:
    return f"source_head:{source_id}"


class SnapshotStore:
    def __init__(
        self,
        ws: Workspace,
        registry: Registry,
        duck_settings: DuckDBSettings | None = None,
        clock: Clock | None = None,
    ) -> None:
        self.ws = ws
        self.registry = registry
        self.duck_settings = duck_settings or DuckDBSettings()
        self.clock: Clock = clock or SystemClock()

    # ---- schema & reads ---------------------------------------------------
    def register_source(self, schema: SourceSchema) -> str:
        sid = f"{schema.source_id}@v{schema.schema_version}"
        with self.registry.tx() as tx:
            tx.put_object(
                "source_schema", sid, schema.model_dump(mode="json"), name=schema.source_id
            )
        return sid

    def get_schema(self, source_id: str, version: int | None = None) -> SourceSchema:
        if version is None:
            objs = self.registry.list_objects("source_schema", name=source_id)
            if not objs:
                raise NotFoundError(f"source {source_id} not registered")
            obj = max(objs, key=lambda o: int(o.manifest["schema_version"]))
        else:
            obj = self.registry.get_object("source_schema", f"{source_id}@v{version}")
        return SourceSchema.model_validate(obj.manifest)

    def head(self, source_id: str) -> str | None:
        p = self.registry.get_pointer(_head_name(source_id))
        return p.value if p else None

    def get_snapshot(self, snapshot_id: str) -> Snapshot:
        obj = self.registry.get_object("snapshot", snapshot_id)
        return Snapshot(snapshot_id, str(obj.manifest["source_id"]), obj.manifest)

    def list_snapshots(self, source_id: str) -> list[Snapshot]:
        return [
            Snapshot(o.id, source_id, o.manifest)
            for o in self.registry.list_objects("snapshot", name=source_id)
        ]

    def file_paths(
        self,
        snapshot: Snapshot,
        *,
        min_event_time: str | None = None,
        max_event_time: str | None = None,
    ) -> list[Path]:
        """Absolute paths of the snapshot's files, pruned by manifest time stats."""
        out = []
        for f in snapshot.files:
            if max_event_time is not None and f.min_event_time > max_event_time:
                continue
            if min_event_time is not None and f.max_event_time < min_event_time:
                continue
            out.append(self.ws.resolve(f.path))
        return out

    def verify(self, snapshot_id: str) -> list[str]:
        """Re-hash every file of a snapshot; return a list of problems."""
        snap = self.get_snapshot(snapshot_id)
        problems = []
        for f in snap.files:
            p = self.ws.resolve(f.path)
            if not p.is_file():
                problems.append(f"missing file {f.path}")
                continue
            if file_sha256(p) != f.sha256:
                problems.append(f"checksum mismatch {f.path}")
                continue
            if pq.ParquetFile(p).metadata.num_rows != f.rows:
                problems.append(f"row count mismatch {f.path}")
        return problems

    def read_table(self, snapshot_id: str) -> pa.Table:
        snap = self.get_snapshot(snapshot_id)
        paths = self.file_paths(snap)
        if not paths:
            schema = self.get_schema(snap.source_id, int(snap.manifest["schema_version"]))
            return schema.arrow_schema().empty_table()
        return pa.concat_tables([pq.read_table(p) for p in paths])

    # ---- ingest -------------------------------------------------------------
    def _existing_index(
        self, snapshot: Snapshot | None, batch: pa.Table, key_names: tuple[str, ...]
    ) -> tuple[dict[tuple[str, int], str], dict[str, tuple[Any, ...]]]:
        by_rev: dict[tuple[str, int], str] = {}
        keys_by_event: dict[str, tuple[Any, ...]] = {}
        if snapshot is None or batch.num_rows == 0:
            return by_rev, keys_by_event
        paths = [str(p) for p in self.file_paths(snapshot)]
        if not paths:
            return by_rev, keys_by_event
        ids = pa.table({"event_id": pc.unique(batch.column("event_id"))})
        key_sql = ", ".join(f'e."{k}"' for k in key_names)
        with duck(self.duck_settings, self.ws.tmp_dir) as con:
            con.register("batch_ids", ids)
            rows = con.execute(
                f"SELECT e.event_id, e.revision, e.content_hash, {key_sql} "
                "FROM read_parquet(?) e JOIN batch_ids b ON e.event_id = b.event_id",
                [paths],
            ).fetchall()
        for r in rows:
            by_rev[(r[0], int(r[1]))] = r[2]
            keys_by_event[r[0]] = tuple(r[3:])
        return by_rev, keys_by_event

    def ingest(
        self,
        schema: SourceSchema,
        raw: pa.Table,
        *,
        batch_label: str | None = None,
        metadata: dict[str, Any] | None = None,
        watermark: dt.datetime | None = None,
    ) -> IngestReport:
        """Ingest one batch. ``watermark``: the batch's declared availability
        watermark (all events with ``available_at <= watermark`` delivered)."""
        with WriterLock(self.ws.lock_path):
            return self._ingest_locked(schema, raw, batch_label, metadata or {}, watermark)

    def _ingest_locked(
        self,
        schema: SourceSchema,
        raw: pa.Table,
        batch_label: str | None,
        metadata: dict[str, Any],
        declared_watermark: dt.datetime | None,
    ) -> IngestReport:
        self.register_source(schema)
        now = self.clock.now()
        if declared_watermark is not None and ensure_utc(declared_watermark) > now:
            raise InvalidInputError(
                "declared watermark is after the ingestion time",
                details={"watermark": iso(declared_watermark), "ingested_at": iso(now)},
            )
        res = validate_events(raw, schema, ingested_at=now)
        head_id = self.head(schema.source_id)
        head = self.get_snapshot(head_id) if head_id else None
        key_names = schema.entity.key_names
        by_rev, keys_by_event = self._existing_index(head, res.accepted, key_names)

        rows = res.accepted.to_pylist()
        keep: list[bool] = []
        extra_rejects: list[tuple[int, str]] = []
        identical = 0
        batch_keys: dict[str, tuple[Any, ...]] = {}
        for i, row in enumerate(rows):
            ident = (row["event_id"], int(row["revision"]))
            key = tuple(row[k] for k in key_names)
            known_key = keys_by_event.get(row["event_id"]) or batch_keys.get(row["event_id"])
            if ident in by_rev:
                if by_rev[ident] == row["content_hash"]:
                    identical += 1
                    keep.append(False)
                else:
                    extra_rejects.append((i, "conflict_with_snapshot"))
                    keep.append(False)
            elif known_key is not None and known_key != key:
                extra_rejects.append((i, "revision_entity_mismatch"))
                keep.append(False)
            else:
                batch_keys.setdefault(row["event_id"], key)
                keep.append(True)
        new_rows = res.accepted.filter(pa.array(keep, pa.bool_()))
        reason_counts = dict(res.reason_counts)
        rejected_tables = [res.rejected] if res.rejected.num_rows else []
        if extra_rejects:
            idx = pa.array([i for i, _ in extra_rejects], pa.int64())
            extra = res.accepted.take(idx).append_column(
                "reason", pa.array([r for _, r in extra_rejects], pa.string())
            )
            rejected_tables.append(extra)
            for _, r in extra_rejects:
                reason_counts[r] = reason_counts.get(r, 0) + 1
        n_rejected = sum(t.num_rows for t in rejected_tables)
        quarantine_rel = None
        sample: list[dict[str, Any]] = []
        if rejected_tables:
            rejected = pa.concat_tables(rejected_tables, promote_options="permissive")
            qid = short_id(
                "qrn",
                {
                    "source": schema.source_id,
                    "hashes": sorted(str(v) for v in rejected.column("event_id").to_pylist()),
                    "at": iso(now),
                },
            )
            qdir = self.ws.quarantine_dir / schema.source_id
            qdir.mkdir(parents=True, exist_ok=True)
            qpath = qdir / f"{qid}.parquet"
            pq.write_table(rejected, qpath)
            quarantine_rel = self.ws.rel(qpath)
            for r in rejected.slice(0, QUARANTINE_SAMPLE).to_pylist():
                sample.append({"event_id": r.get("event_id"), "reason": r.get("reason")})

        base = IngestReport(
            source_id=schema.source_id,
            status="no_change",
            snapshot_id=head_id,
            parent_snapshot_id=head_id,
            segment_id=None,
            received=raw.num_rows,
            new_rows=new_rows.num_rows,
            identical_existing=identical,
            duplicates_in_batch=res.duplicate_identical,
            rejected=n_rejected,
            reason_counts=reason_counts,
            quarantine_path=quarantine_rel,
            rejected_sample=sample,
        )
        if new_rows.num_rows == 0:
            # the watermark is snapshot metadata: without new rows there is no new
            # snapshot to carry an advanced watermark (documented limitation)
            if head is not None:
                base.availability_watermark = iso(head.watermark)
            return base

        parent_wm = head.watermark if head is not None else None
        if declared_watermark is not None:
            batch_wm, wm_source = ensure_utc(declared_watermark), "declared"
        else:
            batch_wm, wm_source = pc.max(new_rows.column("available_at")).as_py(), "inferred"
        wm = batch_wm if parent_wm is None else max(parent_wm, batch_wm)
        late_rows = 0
        if parent_wm is not None:
            late_rows = int(
                pc.sum(
                    pc.less_equal(
                        new_rows.column("available_at"),
                        pa.scalar(parent_wm, new_rows.schema.field("available_at").type),
                    )
                ).as_py()
                or 0
            )
        base.availability_watermark = iso(wm)
        base.watermark_source = wm_source
        base.late_rows = late_rows

        seg_manifest = self._write_segment(schema, new_rows)
        segment_id = str(seg_manifest["segment_id"])
        segments = list(head.manifest["segments"]) if head else []
        segments.append(seg_manifest)
        snap_manifest = self._snapshot_manifest(schema, segments, head_id)
        snapshot_id = str(snap_manifest["snapshot_id"])
        maybe_fail("snapshot.before_commit")
        with self.registry.tx() as tx:
            tx.put_object("segment", segment_id, seg_manifest, name=schema.source_id)
            tx.put_object(
                "snapshot",
                snapshot_id,
                {
                    **snap_manifest,
                    "availability_watermark": iso(wm),
                    "watermark_source": wm_source,
                    "late_rows": late_rows,
                    "run": {"created_at": iso(now), "label": batch_label, **metadata},
                },
                name=schema.source_id,
                identity=snap_manifest["identity"],
            )
            tx.set_pointer(_head_name(schema.source_id), snapshot_id, expected=head_id)
            tx.audit(
                "ingest",
                snapshot_id,
                {
                    "source_id": schema.source_id,
                    "segment_id": segment_id,
                    "new_rows": new_rows.num_rows,
                    "rejected": n_rejected,
                    "identical_existing": identical,
                    "label": batch_label,
                    "availability_watermark": iso(wm),
                    "late_rows": late_rows,
                },
            )
        maybe_fail("snapshot.after_commit")
        base.status = "published"
        base.snapshot_id = snapshot_id
        base.segment_id = segment_id
        return base

    def _write_segment(self, schema: SourceSchema, rows: pa.Table) -> dict[str, Any]:
        hashes = [str(h) for h in rows.column("content_hash").to_pylist()]
        digest = set_fingerprint(hashes)
        segment_id = short_id(
            "seg",
            {
                "source": schema.source_id,
                "schema": schema.fingerprint(),
                "set": digest,
                "rows": len(hashes),
            },
        )
        key_sort = [(k, "ascending") for k in schema.entity.key_names]
        rows = rows.sort_by(
            [
                *key_sort,
                ("event_time", "ascending"),
                ("event_id", "ascending"),
                ("revision", "ascending"),
            ]
        )
        month = pc.strftime(rows.column("event_time"), format="%Y-%m")
        ensure_free_space(self.ws.staging_dir, rows.nbytes)  # in-memory size bounds the file
        staging = self.ws.staging_dir / f"{segment_id}.{secrets.token_hex(4)}"
        staging.mkdir(parents=True)
        final = self.ws.sources_dir / schema.source_id / "segments" / segment_id
        files_meta = []
        for m in sorted(set(month.to_pylist())):
            part = rows.filter(pc.equal(month, m))
            name = f"part-{m}.parquet"
            pq.write_table(part, staging / name, compression="zstd")
            et, av = part.column("event_time"), part.column("available_at")
            files_meta.append(
                {
                    "name": name,
                    "sha256": file_sha256(staging / name),
                    "rows": part.num_rows,
                    "min_event_time": iso(pc.min(et).as_py()),
                    "max_event_time": iso(pc.max(et).as_py()),
                    "min_available_at": iso(pc.min(av).as_py()),
                    "max_available_at": iso(pc.max(av).as_py()),
                }
            )
        maybe_fail("snapshot.after_staging")
        if final.exists():
            if self.registry.find_object("segment", segment_id) is not None:
                shutil.rmtree(staging)
                raise ConflictError(f"segment {segment_id} already committed")
            shutil.rmtree(final)  # orphan from an interrupted run; owned by us, unreferenced
        final.parent.mkdir(parents=True, exist_ok=True)
        atomic_replace(staging, final)
        files = []
        for fm in files_meta:
            files.append(
                {
                    "path": self.ws.rel(final / str(fm.pop("name"))),
                    **fm,
                }
            )
        return {
            "segment_id": segment_id,
            "source_id": schema.source_id,
            "content_digest": digest,
            "rows": rows.num_rows,
            "files": files,
        }

    def _snapshot_manifest(
        self, schema: SourceSchema, segments: list[dict[str, Any]], parent: str | None
    ) -> dict[str, Any]:
        files = [f for s in segments for f in s["files"]]
        rows = sum(int(s["rows"]) for s in segments)
        fingerprint = combine_fingerprints([str(s["content_digest"]) for s in segments])
        identity = {
            "source_id": schema.source_id,
            "schema_fingerprint": schema.fingerprint(),
            "row_count": rows,
            "content_fingerprint": fingerprint,
        }
        snapshot_id = short_id("snap", identity)
        return {
            "snapshot_id": snapshot_id,
            "source_id": schema.source_id,
            "schema_version": schema.schema_version,
            "schema_fingerprint": schema.fingerprint(),
            "parent_snapshot_id": parent,
            "segments": segments,
            "row_count": rows,
            "min_event_time": min(f["min_event_time"] for f in files),
            "max_event_time": max(f["max_event_time"] for f in files),
            "min_available_at": min(f["min_available_at"] for f in files),
            "max_available_at": max(f["max_available_at"] for f in files),
            "identity": identity,
        }

    def verify_files_exist(self, snapshot_id: str) -> None:
        problems = self.verify(snapshot_id)
        if problems:
            raise IntegrityError(
                f"snapshot {snapshot_id} failed verification", details={"problems": problems[:20]}
            )

    def reconcile(self, *, dry_run: bool = True) -> dict[str, list[str]]:
        """Find (and optionally delete) unreferenced staging dirs and orphan segments."""
        referenced = {o.id for o in self.registry.list_objects("segment")}
        stale_staging = [p for p in self.ws.staging_dir.glob("seg_*") if p.is_dir()]
        orphan_segments = []
        for src in self.ws.sources_dir.glob("*/segments/*"):
            if src.is_dir() and src.name not in referenced:
                orphan_segments.append(src)
        if not dry_run:
            with WriterLock(self.ws.lock_path):
                for p in stale_staging + orphan_segments:
                    shutil.rmtree(p)
        return {
            "staging": [self.ws.rel(p) for p in stale_staging],
            "orphan_segments": [self.ws.rel(p) for p in orphan_segments],
        }
