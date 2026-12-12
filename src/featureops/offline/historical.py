"""Point-in-time correct historical feature retrieval (DuckDB SQL).

``get_historical_features`` compiles a registered feature set into one SQL
query per observation batch:

1. ``cand``  - events of the observation's entity with
   ``available_at <= cutoff`` (as-known mode), ``event_time <= t`` (or ``< t``)
   and ``event_time > t - max_window``;
2. ``revs``  - for events that have several revisions in the snapshot, the
   highest revision visible at the observation's cutoff (computed over *all*
   revisions in *all* snapshot files - ``allrev`` is never pruned by event
   time - so a correction that moves an event out of the window, even into a
   different month file, removes it rather than resurrecting the older
   revision);
3. ``vis``   - candidates that are the visible revision;
4. one aggregate per feature with ``FILTER (WHERE window AND filters)`` over a
   LEFT JOIN, so observations without history are preserved;
5. derived features (ratio) and missing-value policies in the outer select.

Floating-point ``sum``/``mean`` are evaluated as ``list_sum``/``list_avg``
over values collected in ``event_id`` order, so results are bitwise
reproducible regardless of DuckDB thread scheduling (a plain parallel
``sum`` is not associative in the last bits, which changed downstream model
selection between otherwise identical runs).

All values (filter literals, defaults, file lists) are bound parameters.
Identifiers come only from validated registry metadata and are quoted.
Labels are never passed into the query.
"""

from __future__ import annotations

import datetime as dt
import hashlib
from dataclasses import dataclass, field
from typing import Any, Literal

import duckdb
import pyarrow as pa
import pyarrow.compute as pc

from featureops.config import DuckDBSettings, Limits
from featureops.contracts.features import TRANSFORM_VERSION, FeatureDef, FeatureSetDef, Filter
from featureops.contracts.observations import validate_observations
from featureops.contracts.schema import SourceSchema, arrow_type
from featureops.errors import InvalidInputError
from featureops.hashing import content_digest
from featureops.ingest.snapshots import Snapshot, SnapshotStore
from featureops.offline.duck import duck, quote_ident
from featureops.registry.features import RegisteredFeatureSet
from featureops.timeutil import iso

CutoffMode = Literal["as_known", "as_revised"]
_SQL_TYPE = {"int64": "BIGINT", "float64": "DOUBLE", "string": "VARCHAR", "bool": "BOOLEAN"}
_UNIT_US = {"s": 1_000_000, "m": 60_000_000, "h": 3_600_000_000, "d": 86_400_000_000}
PROVENANCE = ("n_events", "latest_event_id", "latest_event_time", "max_available_at")


@dataclass(frozen=True)
class CutoffPolicy:
    """How source knowledge is bounded for each observation.

    * ``as_known`` (default, required for training): only event revisions
      with ``available_at <= cutoff_time`` are visible - what the system could
      have known at the time.
    * ``as_revised``: latest revision in the snapshot regardless of when it
      became available - revised historical truth for analysis/backfills.
      Not point-in-time safe for training; the leakage audit flags it.
    """

    mode: CutoffMode = "as_known"

    def to_dict(self) -> dict[str, Any]:
        return {"mode": self.mode}


@dataclass
class HistoricalResult:
    table: pa.Table
    lineage: dict[str, Any] = field(default_factory=dict)


def provenance_column(fs_name: str, what: str) -> str:
    return f"_{fs_name}__{what}"


class _Params:
    def __init__(self) -> None:
        self.values: dict[str, Any] = {}

    def add(self, value: Any) -> str:
        name = f"p{len(self.values)}"
        self.values[name] = value
        return f"${name}"


def _filter_sql(flt: Filter, params: _Params) -> str:
    col = f"v.{quote_ident(flt.field)}"
    if flt.op == "is_null":
        return f"{col} IS NULL"
    if flt.op == "not_null":
        return f"{col} IS NOT NULL"
    if flt.op == "in":
        assert isinstance(flt.value, tuple)
        return f"{col} IN ({', '.join(params.add(v) for v in flt.value)})"
    op = {"eq": "=", "ne": "<>", "gt": ">", "ge": ">=", "lt": "<", "le": "<="}[flt.op]
    return f"{col} {op} {params.add(flt.value)}"


def _condition(feat: FeatureDef, params: _Params) -> str:
    parts = [f"v.event_time > v.__t - INTERVAL ({int(feat.window_seconds())}) SECOND"]
    parts += [_filter_sql(f, params) for f in feat.filters]
    return " AND ".join(parts)


def _aggregate(feat: FeatureDef, params: _Params) -> str:
    cond = _condition(feat, params)
    col = f"v.{quote_ident(feat.field)}" if feat.field else None
    t = feat.transform
    if t == "count":
        return f"count(v.event_id) FILTER (WHERE {cond})"
    if t == "distinct_count":
        return f"count(DISTINCT {col}) FILTER (WHERE {cond})"
    if t == "sum":
        # deterministic summation order (see module docstring)
        return f"coalesce(list_sum(list({col} ORDER BY v.event_id) FILTER (WHERE {cond})), 0)"
    if t == "mean":
        return f"list_avg(list({col} ORDER BY v.event_id) FILTER (WHERE {cond}))"
    if t in ("min", "max"):
        return f"{t}({col}) FILTER (WHERE {cond})"
    if t == "latest":
        return (
            f"first({col} ORDER BY v.event_time DESC, v.event_id DESC) "
            f"FILTER (WHERE {cond} AND {col} IS NOT NULL)"
        )
    if t == "recency":
        return f"max(v.event_time) FILTER (WHERE {cond})"
    raise AssertionError(t)


def compile_feature_set_sql(
    fs: FeatureSetDef, schema: SourceSchema, mode: CutoffMode
) -> tuple[str, dict[str, Any]]:
    """Return (sql, params) expecting relation ``obs`` and ``$files``/``$all_files``.

    ``$files`` may be pruned to files overlapping the batch's event-time range;
    ``$all_files`` must list every file of the snapshot (revision visibility).
    """
    params = _Params()
    keys = schema.entity.key_names
    needed = sorted(
        {f.field for f in fs.features if f.field}
        | {flt.field for f in fs.features for flt in f.filters}
    )
    payload = "".join(f", e.{quote_ident(c)}" for c in needed)
    key_join = " AND ".join(f"e.{quote_ident(k)} = o.{quote_ident(k)}" for k in keys)
    upper = "<=" if fs.window_upper == "inclusive" else "<"
    max_w = int(fs.max_window_seconds())
    avail_cand = "AND e.available_at <= o.__k" if mode == "as_known" else ""
    avail_rev = "AND e.available_at <= o.__k" if mode == "as_known" else ""

    agg_cols = []
    for f in fs.features:
        if f.transform != "ratio":
            agg_cols.append(f"{_aggregate(f, params)} AS {quote_ident('__agg_' + f.name)}")
    prov = [
        "count(v.event_id) AS __n_events",
        "first(v.event_id ORDER BY v.event_time DESC, v.event_id DESC) AS __latest_event_id",
        "max(v.event_time) AS __latest_event_time",
        "max(v.available_at) AS __max_available_at",
    ]

    exprs: dict[str, str] = {}
    for name in fs.topological_order():
        f = fs.feature(name)
        agg = f"a.{quote_ident('__agg_' + f.name)}"
        if f.transform == "recency":
            raw = f"(epoch_us(a.__t) - epoch_us({agg})) / {float(_UNIT_US[f.unit])}"
        elif f.transform == "ratio":
            assert f.inputs is not None
            num, den = exprs[f.inputs[0]], exprs[f.inputs[1]]
            zero = "NULL" if f.zero_denominator == "null" else "0.0"
            raw = (
                f"CASE WHEN ({num}) IS NULL OR ({den}) IS NULL THEN NULL "
                f"WHEN ({den}) = 0 THEN {zero} "
                f"ELSE CAST(({num}) AS DOUBLE) / CAST(({den}) AS DOUBLE) END"
            )
        else:
            raw = agg
        typed = f"CAST(({raw}) AS {_SQL_TYPE[f.dtype]})"
        if f.missing.policy == "default":
            typed = (
                f"coalesce({typed}, CAST({params.add(f.missing.value)} AS {_SQL_TYPE[f.dtype]}))"
            )
        exprs[name] = typed
    outer = ", ".join(f"{exprs[f.name]} AS {quote_ident(f.name)}" for f in fs.features)
    prov_out = ", ".join(
        f"a.__{p} AS {quote_ident(provenance_column(fs.name, p))}" for p in PROVENANCE
    )
    sql = f"""
WITH ev AS (SELECT * FROM read_parquet($files)),
allrev AS (SELECT event_id, revision, available_at FROM read_parquet($all_files)),
cand AS (
  SELECT o.__row, o.__t, e.event_id, e.revision, e.event_time, e.available_at{payload}
  FROM obs o JOIN ev e
    ON {key_join}
   AND e.event_time {upper} o.__t
   AND e.event_time > o.__t - INTERVAL ({max_w}) SECOND
   {avail_cand}
),
multi AS (SELECT event_id FROM allrev GROUP BY event_id HAVING count(*) > 1),
revs AS (
  SELECT c.__row, c.event_id, max(e.revision) AS max_rev
  FROM (SELECT DISTINCT c.__row, c.event_id FROM cand c JOIN multi m ON m.event_id = c.event_id) c
  JOIN obs o ON o.__row = c.__row
  JOIN allrev e ON e.event_id = c.event_id {avail_rev}
  GROUP BY c.__row, c.event_id
),
vis AS (
  SELECT c.* FROM cand c
  LEFT JOIN revs r ON r.__row = c.__row AND r.event_id = c.event_id
  WHERE r.max_rev IS NULL OR c.revision = r.max_rev
),
agg AS (
  SELECT o.__row, o.__t, {", ".join(agg_cols)}, {", ".join(prov)}
  FROM obs o LEFT JOIN vis v ON v.__row = o.__row
  GROUP BY o.__row, o.__t
)
SELECT a.__row, {outer}, {prov_out}
FROM agg a ORDER BY a.__row
"""
    return sql, params.values


def observations_digest(obs: pa.Table, key_names: tuple[str, ...]) -> str:
    """Digest of the observation spine (ids, keys, times) - labels excluded."""
    cols = ["observation_id", *key_names, "prediction_time", "cutoff_time"]
    t = obs.select(cols).sort_by([("observation_id", "ascending")])
    h = hashlib.sha256()
    for batch in t.to_batches(max_chunksize=50_000):
        for row in zip(*(batch.column(c).to_pylist() for c in cols), strict=True):
            h.update(repr(row).encode("utf-8"))
            h.update(b"\n")
    return h.hexdigest()


class HistoricalRetriever:
    def __init__(
        self,
        snapshots: SnapshotStore,
        duck_settings: DuckDBSettings | None = None,
        limits: Limits | None = None,
    ) -> None:
        self.snapshots = snapshots
        self.duck_settings = duck_settings or DuckDBSettings()
        self.limits = limits or Limits()

    def get_historical_features(
        self,
        observations: pa.Table,
        feature_sets: RegisteredFeatureSet | list[RegisteredFeatureSet],
        snapshot_ids: dict[str, str],
        cutoff_policy: CutoffPolicy | None = None,
        *,
        include_provenance: bool = True,
        validated: bool = False,
    ) -> HistoricalResult:
        policy = cutoff_policy or CutoffPolicy()
        sets = [feature_sets] if isinstance(feature_sets, RegisteredFeatureSet) else feature_sets
        if not sets:
            raise InvalidInputError("at least one feature set is required")
        entity_names = {r.definition.entity for r in sets}
        if len(entity_names) != 1:
            raise InvalidInputError("all feature sets must share one entity")
        all_names: list[str] = [n for r in sets for n in r.definition.feature_names]
        dupes = sorted({n for n in all_names if all_names.count(n) > 1})
        if dupes:
            raise InvalidInputError(f"ambiguous feature names across sets: {dupes}")
        schemas: list[tuple[RegisteredFeatureSet, SourceSchema, Snapshot]] = []
        for r in sets:
            fs = r.definition
            schema = self.snapshots.get_schema(fs.source, fs.source_schema_version)
            if schema.fingerprint() != r.source_fingerprint:
                raise InvalidInputError(f"{fs.version_id}: source schema fingerprint mismatch")
            sid = snapshot_ids.get(fs.source)
            if sid is None:
                raise InvalidInputError(f"no snapshot pinned for source {fs.source}")
            snap = self.snapshots.get_snapshot(sid)
            if snap.source_id != fs.source:
                raise InvalidInputError(f"snapshot {sid} is not a snapshot of {fs.source}")
            schemas.append((r, schema, snap))
        entity = schemas[0][1].entity
        obs = observations if validated else validate_observations(observations, entity)
        key_names = entity.key_names
        n = obs.num_rows
        spine_cols = ["observation_id", *key_names, "prediction_time", "cutoff_time"]
        pieces: list[pa.Table] = []
        batch_size = self.limits.observation_batch_size
        with duck(self.duck_settings, self.snapshots.ws.tmp_dir) as con:
            for start in range(0, n, batch_size):
                batch = obs.slice(start, batch_size)
                pieces.append(self._run_batch(con, batch, start, schemas, policy, key_names))
        result = pa.concat_tables(pieces) if pieces else None
        out = obs.select(spine_cols)
        if result is not None and result.num_rows:
            for name in result.column_names:
                if name == "__row":
                    continue
                if not include_provenance and name.startswith("_"):
                    continue
                out = out.append_column(name, result.column(name))
        else:
            for r, _, _ in schemas:
                for f in r.definition.features:
                    out = out.append_column(f.name, pa.nulls(0, arrow_type(f.dtype)))
        lineage = {
            "feature_sets": [
                {"version_id": r.version_id, "fingerprint": r.fingerprint} for r, _, _ in schemas
            ],
            "snapshots": {s.source_id: s.snapshot_id for _, _, s in schemas},
            "cutoff_policy": policy.to_dict(),
            "window_upper": {r.version_id: r.definition.window_upper for r, _, _ in schemas},
            "observations_digest": observations_digest(obs, key_names),
            "rows": n,
            "transform_version": TRANSFORM_VERSION,
            "engine": f"duckdb {duckdb.__version__}",
        }
        lineage["lineage_id"] = "hist_" + content_digest(lineage)[:16]
        return HistoricalResult(out, lineage)

    def _run_batch(
        self,
        con: duckdb.DuckDBPyConnection,
        batch: pa.Table,
        offset: int,
        schemas: list[tuple[RegisteredFeatureSet, SourceSchema, Snapshot]],
        policy: CutoffPolicy,
        key_names: tuple[str, ...],
    ) -> pa.Table:
        rows = pa.array(range(offset, offset + batch.num_rows), pa.int64())
        obs_rel = pa.table(
            {
                "__row": rows,
                **{k: batch.column(k) for k in key_names},
                "__t": batch.column("prediction_time"),
                "__k": batch.column("cutoff_time"),
            }
        )
        con.register("obs", obs_rel)
        try:
            out: pa.Table | None = None
            t_min = pc.min(batch.column("prediction_time")).as_py()
            t_max = pc.max(batch.column("prediction_time")).as_py()
            for r, schema, snap in schemas:
                fs = r.definition
                lo = iso(t_min - dt.timedelta(seconds=fs.max_window_seconds()))
                all_files = [str(p) for p in self.snapshots.file_paths(snap)]
                files = [
                    str(p)
                    for p in self.snapshots.file_paths(
                        snap, min_event_time=lo, max_event_time=iso(t_max)
                    )
                ]
                sql, params = compile_feature_set_sql(fs, schema, policy.mode)
                res: pa.Table
                if files:
                    res = con.sql(
                        sql, params={**params, "files": files, "all_files": all_files}
                    ).to_arrow_table()
                else:
                    res = self._empty_history(con, fs, schema, policy)
                if out is None:
                    out = res
                else:
                    for name in res.column_names:
                        if name != "__row":
                            out = out.append_column(name, res.column(name))
            assert out is not None
            return out
        finally:
            con.unregister("obs")

    def _empty_history(
        self,
        con: duckdb.DuckDBPyConnection,
        fs: FeatureSetDef,
        schema: SourceSchema,
        policy: CutoffPolicy,
    ) -> pa.Table:
        """No snapshot files overlap the batch: evaluate over an empty event relation."""
        empty = schema.arrow_schema().empty_table()
        con.register("__empty_ev", empty)
        try:
            sql, params = compile_feature_set_sql(fs, schema, policy.mode)
            sql = sql.replace("read_parquet($files)", "__empty_ev").replace(
                "read_parquet($all_files)", "__empty_ev"
            )
            return con.sql(sql, params=params).to_arrow_table()
        finally:
            con.unregister("__empty_ev")
