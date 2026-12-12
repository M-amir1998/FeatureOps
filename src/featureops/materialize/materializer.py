"""Materialization: offline snapshot -> online generation, with atomic publish.

The generation's rows are computed by the *same* historical retrieval code
used for training datasets, with one observation per entity at
``prediction_time = cutoff_time = as_of``. That is what makes offline/online
parity a property of the design rather than of two implementations.

Protocol (single materializer per workspace, holds the writer lock):

1. derive a deterministic ``generation_id`` from (feature set fingerprint,
   snapshot id, as_of, transform version) - re-running is idempotent;
2. record the generation manifest in the registry with status ``staged``;
3. write rows to a staging generation in bounded batches;
4. verify row count and checksum, then publish (pointer CAS) in the online
   store; previous generation remains readable until the switch;
5. mark the registry status ``published``.

``as_of`` defaults to the snapshot's availability watermark and may not
exceed it: a generation computed past the watermark could later disagree with
offline retrieval at the same ``as_of`` once the missing batches arrive.

The registry and the online store are separate databases: there is no
cross-store transaction. A crash between 4 and 5 is repaired by
``reconcile`` (the online store's pointer is the serving authority).
"""

from __future__ import annotations

import datetime as dt
from dataclasses import asdict, dataclass
from typing import Any

import pyarrow as pa

from featureops.contracts.entities import encode_entity_key
from featureops.contracts.features import TRANSFORM_VERSION
from featureops.contracts.schema import TS_TYPE
from featureops.errors import InvalidInputError, NotFoundError
from featureops.failpoints import maybe_fail
from featureops.hashing import short_id
from featureops.ingest.snapshots import SnapshotStore
from featureops.locking import WriterLock
from featureops.offline.duck import duck, quote_ident
from featureops.offline.historical import CutoffPolicy, HistoricalRetriever, provenance_column
from featureops.online.store import SQLiteOnlineStore, encode_payload, rows_checksum
from featureops.registry.features import FeatureRegistry, RegisteredFeatureSet
from featureops.registry.store import Registry
from featureops.timeutil import Clock, SystemClock, ensure_utc, iso

GEN_KIND = "generation"


@dataclass
class MaterializationReport:
    generation_id: str
    feature_set_version: str
    snapshot_id: str
    as_of: str
    status: str  # published | already_published
    rows: int
    checksum: str
    previous_generation_id: str | None
    duration_s: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class Materializer:
    def __init__(
        self,
        snapshots: SnapshotStore,
        features: FeatureRegistry,
        online: SQLiteOnlineStore,
        registry: Registry,
        retriever: HistoricalRetriever,
        clock: Clock | None = None,
        write_batch: int = 5000,
    ) -> None:
        self.snapshots = snapshots
        self.features = features
        self.online = online
        self.registry = registry
        self.retriever = retriever
        self.clock: Clock = clock or SystemClock()
        self.write_batch = write_batch

    @staticmethod
    def generation_id_for(reg: RegisteredFeatureSet, snapshot_id: str, as_of: dt.datetime) -> str:
        return short_id(
            "gen",
            {
                "feature_set": reg.version_id,
                "fingerprint": reg.fingerprint,
                "snapshot": snapshot_id,
                "as_of": iso(as_of),
                "cutoff": iso(as_of),
                "transform_version": TRANSFORM_VERSION,
            },
        )

    def entity_universe(
        self, reg: RegisteredFeatureSet, snapshot_id: str, as_of: dt.datetime
    ) -> pa.Table:
        """Distinct entity keys with at least one event revision available at ``as_of``."""
        snap = self.snapshots.get_snapshot(snapshot_id)
        schema = self.snapshots.get_schema(
            reg.definition.source, reg.definition.source_schema_version
        )
        keys = schema.entity.key_names
        files = [str(p) for p in self.snapshots.file_paths(snap, max_event_time=iso(as_of))]
        cols = ", ".join(quote_ident(k) for k in keys)
        if not files:
            return pa.table({k: pa.array([], pa.string()) for k in keys})
        with duck(self.retriever.duck_settings, self.snapshots.ws.tmp_dir) as con:
            return con.sql(
                f"SELECT DISTINCT {cols} FROM read_parquet($files) "
                f"WHERE available_at <= $asof ORDER BY {cols}",
                params={"files": files, "asof": as_of},
            ).to_arrow_table()

    def entity_observations(
        self, reg: RegisteredFeatureSet, snapshot_id: str, as_of: dt.datetime
    ) -> pa.Table:
        """One observation per known entity at ``prediction_time = cutoff_time = as_of``.

        ``observation_id`` is the encoded entity key. Shared by materialization
        and backfills so both evaluate exactly the same spine.
        """
        schema = self.snapshots.get_schema(
            reg.definition.source, reg.definition.source_schema_version
        )
        entity = schema.entity
        universe = self.entity_universe(reg, snapshot_id, as_of)
        n = universe.num_rows
        enc = [
            encode_entity_key(entity, [universe.column(k)[i].as_py() for k in entity.key_names])
            for i in range(n)
        ]
        return pa.table(
            {
                "observation_id": pa.array(enc, pa.string()),
                **{k: universe.column(k) for k in entity.key_names},
                "prediction_time": pa.array([as_of] * n, TS_TYPE),
                "cutoff_time": pa.array([as_of] * n, TS_TYPE),
            }
        )

    def materialize(
        self,
        feature_set_version: str,
        as_of: dt.datetime | None = None,
        snapshot_id: str | None = None,
        *,
        allow_backwards: bool = False,
    ) -> MaterializationReport:
        """Materialize at ``as_of`` (default: the snapshot's availability watermark)."""
        with WriterLock(self.snapshots.ws.lock_path):
            return self._materialize(
                feature_set_version,
                ensure_utc(as_of) if as_of is not None else None,
                snapshot_id,
                allow_backwards,
            )

    def _materialize(
        self,
        fsv: str,
        requested_as_of: dt.datetime | None,
        snapshot_id: str | None,
        allow_backwards: bool,
    ) -> MaterializationReport:
        import time

        started = time.monotonic()
        reg = self.features.get(fsv)
        fs = reg.definition
        snap_id = snapshot_id or self.snapshots.head(fs.source)
        if snap_id is None:
            raise NotFoundError(f"source {fs.source} has no snapshot to materialize")
        snap = self.snapshots.get_snapshot(snap_id)
        watermark = snap.watermark
        as_of = requested_as_of if requested_as_of is not None else watermark
        if as_of > watermark:
            raise InvalidInputError(
                "as_of is beyond the snapshot's availability watermark; events available "
                "before as_of may not have been ingested yet",
                details={
                    "reason": "as_of_beyond_watermark",
                    "as_of": iso(as_of),
                    "availability_watermark": iso(watermark),
                    "snapshot_id": snap_id,
                },
            )
        if iso(as_of) < str(snap.manifest["min_available_at"]):
            raise InvalidInputError("as_of precedes all available data in the snapshot")
        gen_id = self.generation_id_for(reg, snap_id, as_of)
        current = self.online.current(fsv)
        existing = self.online.find_generation(gen_id)
        if existing is not None and existing.status == "published":
            # A retry after a crash between online publish and registry update
            # repairs the registry and records the repair in the audit log.
            self._record(
                reg,
                gen_id,
                {
                    **existing.manifest,
                    "row_count": existing.row_count,
                    "checksum": existing.checksum,
                },
                "published",
                recovered_via="retry",
            )
            return MaterializationReport(
                gen_id,
                fsv,
                snap_id,
                iso(as_of),
                "already_published",
                int(existing.row_count or 0),
                str(existing.checksum),
                current.generation_id if current else None,
                time.monotonic() - started,
            )
        schema = self.snapshots.get_schema(fs.source, fs.source_schema_version)
        entity = schema.entity
        obs = self.entity_observations(reg, snap_id, as_of)
        n = obs.num_rows
        empty_obs = pa.table(
            {
                "observation_id": pa.array(["__empty__"], pa.string()),
                **{
                    k.name: pa.array(["__no_such_entity__" if k.dtype == "string" else -1])
                    for k in entity.keys
                },
                "prediction_time": pa.array([as_of], TS_TYPE),
                "cutoff_time": pa.array([as_of], TS_TYPE),
            }
        )
        empty_vals = self.retriever.get_historical_features(
            empty_obs,
            reg,
            {fs.source: snap_id},
            CutoffPolicy("as_known"),
            include_provenance=False,
        ).table.to_pylist()[0]
        manifest = {
            "generation_id": gen_id,
            "feature_set_version": fsv,
            "fingerprint": reg.fingerprint,
            "snapshot_id": snap_id,
            "source": fs.source,
            "as_of": iso(as_of),
            "cutoff": iso(as_of),
            "transform_version": TRANSFORM_VERSION,
            "feature_names": list(fs.feature_names),
            "dtypes": [f.dtype for f in fs.features],
            "ttl": fs.ttl,
            "source_watermark": iso(watermark),
            "watermark_lag_seconds": (self.clock.now() - watermark).total_seconds(),
            "entity_count": n,
            "empty_history_values": [empty_vals[name] for name in fs.feature_names],
        }
        self._record(reg, gen_id, None, "staged")
        self.online.begin_generation(gen_id, fsv, reg.fingerprint, iso(as_of), manifest)
        latest_col = provenance_column(fs.name, "latest_event_time")
        all_rows: list[tuple[str, str]] = []
        batch_size = self.write_batch
        for start in range(0, n, batch_size):
            part = self.retriever.get_historical_features(
                obs.slice(start, batch_size),
                reg,
                {fs.source: snap_id},
                CutoffPolicy("as_known"),
                validated=True,
            ).table
            cols = {name: part.column(name).to_pylist() for name in fs.feature_names}
            latest = part.column(latest_col).to_pylist()
            keys = part.column("observation_id").to_pylist()
            rows = []
            for i, key in enumerate(keys):
                values = [cols[name][i] for name in fs.feature_names]
                lt = latest[i]
                rows.append((str(key), encode_payload(values, iso(lt) if lt else None)))
            self.online.write_batch(gen_id, rows)
            all_rows.extend(rows)
            maybe_fail("materialize.mid_write")
        checksum = rows_checksum(all_rows)
        count, stored_checksum = self.online.verify_generation(gen_id)
        if count != n or stored_checksum != checksum:
            from featureops.errors import IntegrityError

            raise IntegrityError("staging generation verification failed")
        maybe_fail("materialize.before_publish")
        self.online.publish(
            gen_id,
            expected_rows=n,
            expected_checksum=checksum,
            expected_current=current.generation_id if current else None,
            allow_backwards=allow_backwards,
        )
        maybe_fail("materialize.after_publish")
        self._record(
            reg,
            gen_id,
            {**manifest, "row_count": n, "checksum": checksum},
            "published",
            audit={
                "feature_set_version": fsv,
                "snapshot_id": snap_id,
                "as_of": iso(as_of),
                "rows": n,
                "previous": current.generation_id if current else None,
            },
        )
        return MaterializationReport(
            gen_id,
            fsv,
            snap_id,
            iso(as_of),
            "published",
            n,
            checksum,
            current.generation_id if current else None,
            time.monotonic() - started,
        )

    def _record(
        self,
        reg: RegisteredFeatureSet,
        gen_id: str,
        manifest: dict[str, Any] | None,
        status: str,
        *,
        audit: dict[str, Any] | None = None,
        recovered_via: str | None = None,
    ) -> None:
        """Upsert the generation object and status in one transaction.

        ``audit`` records a normal publish. ``recovered_via`` records a
        ``materialize.publish_recovered`` event, only if this call is what moves
        the registry status to ``published`` (the online store had already
        published the generation).
        """
        with self.registry.tx() as tx:
            if manifest is not None:
                identity = {
                    k: manifest[k]
                    for k in (
                        "generation_id",
                        "feature_set_version",
                        "fingerprint",
                        "snapshot_id",
                        "as_of",
                    )
                }
                tx.put_object(GEN_KIND, gen_id, manifest, name=reg.version_id, identity=identity)
            changed = tx.get_status(GEN_KIND, gen_id) != status
            if changed:
                tx.set_status(GEN_KIND, gen_id, status)
            if audit is not None:
                tx.audit("materialize.publish", gen_id, audit)
            elif recovered_via is not None and changed and status == "published":
                tx.audit(
                    "materialize.publish_recovered",
                    gen_id,
                    {
                        "feature_set_version": reg.version_id,
                        "via": recovered_via,
                        "rows": (manifest or {}).get("row_count"),
                        "checksum": (manifest or {}).get("checksum"),
                    },
                )

    def reconcile(self, feature_set_version: str) -> dict[str, list[str]]:
        """Align registry generation status with the online store (serving authority)."""
        fixed, orphans = [], []
        for gen in self.online.list_generations(feature_set_version):
            status = self.registry.get_status(GEN_KIND, gen.generation_id)
            if gen.status == "published" and status != "published":
                reg = self.features.get(feature_set_version)
                self._record(
                    reg,
                    gen.generation_id,
                    {**gen.manifest, "row_count": gen.row_count, "checksum": gen.checksum},
                    "published",
                    recovered_via="reconcile",
                )
                fixed.append(gen.generation_id)
            elif gen.status == "staging":
                orphans.append(gen.generation_id)
        return {"registry_status_fixed": fixed, "staging_generations": orphans}

    def rollback(self, feature_set_version: str, to_generation_id: str, reason: str = "") -> None:
        with WriterLock(self.snapshots.ws.lock_path):
            self.online.rollback(feature_set_version, to_generation_id, reason)
            with self.registry.tx() as tx:
                tx.audit(
                    "materialize.rollback",
                    to_generation_id,
                    {"feature_set_version": feature_set_version, "reason": reason},
                )
