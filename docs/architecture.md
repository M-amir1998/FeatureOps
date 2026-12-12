# Architecture

![Conceptual architecture: event snapshots and one feature definition feed an offline point-in-time join for training and an online materialization for serving](assets/architecture.svg)

FeatureOps is a single-process Python library with a CLI and an HTTP API. It
keeps all state in one *workspace* directory, plus a read-only *feature repo*
that holds the YAML definitions. There are no daemons and no services. A
second process can serve or read while one process writes.

## Components

| module | responsibility |
|---|---|
| `contracts` | typed entities, source schemas, feature definitions; content fingerprints |
| `ingest` | validate event batches, quarantine bad rows, publish immutable source snapshots |
| `registry` | authoritative SQLite metadata: immutable manifests, compare-and-set pointers, status, audit log, pipeline state |
| `offline` | point-in-time historical retrieval in DuckDB, an independent Python oracle, a leakage audit |
| `training` | label eligibility, embargoed temporal splits, CPU models, immutable runs, checksummed bundles, negative controls |
| `materialize` | compute an online generation with the offline SQL and publish it atomically; parity checks; reconcile |
| `online` | SQLite online store: staged and published generations, the `current` pointer, retention, the switch log |
| `serving` | release gates, promotion and rollback, the transport-independent prediction service, the FastAPI app |
| `pipelines` | durable DAG runner with resumable runs; `refresh` and `train` pipelines; chunked backfills |
| `monitoring` | frozen reference profiles; freshness, source, quality and drift checks; static reports |
| `integrity`, `timeline`, `lineage` | re-hash every artifact; build an ordered incident timeline; build a lineage graph from manifests |
| `bench`, `demo` | benchmark harness; deterministic synthetic end-to-end demo |

## Workspace layout

```
<workspace>/
  registry.db          authoritative metadata (SQLite, WAL)
  online.db            online store (SQLite, WAL); derived, rebuildable
  writer.lock          single-writer OS lock
  sources/<source>/segments/<segment_id>/...parquet   immutable event segments
  datasets/<dataset_id>/{data.parquet, manifest.json}  immutable training datasets
  artifacts/runs/<run_id>/, artifacts/bundles/<bundle_id>/   models and bundles
  backfills/<backfill_id>/...                          backfill chunk files
  results/{demo,monitoring}/                           reports
  staging/, tmp/, quarantine/                          in-flight writes, DuckDB spill, rejected rows
```

- **Relative paths.** Manifests store paths relative to the workspace. Every
  path read back from a manifest goes through a path policy that rejects
  traversal, absolute paths, NUL bytes and symlink escapes.
- **No globbing.** Readers open only files listed in committed manifests, so
  a crashed write leaves unreferenced files that nothing reads.

## Lifecycle

1. **Ingest.** A batch is validated. Rejected rows go to `quarantine/` with a
   reason code. Accepted rows are written to a staging directory as
   month-partitioned Parquet, moved into `sources/`, and committed: the
   segment manifest, the snapshot manifest and the source head pointer move
   in one registry transaction (compare-and-set on the previous head).
2. **Register.** Feature set versions are validated against their source
   schema and registered. A version is immutable once published.
3. **Retrieve.** A point-in-time join computes features for observations
   `(entity, prediction_time t, cutoff_time k)`. The rules are in
   [temporal-semantics.md](temporal-semantics.md).
4. **Build a dataset.** The build checks label eligibility, joins features
   (labels never enter retrieval), splits by time with an embargo, and runs
   the leakage audit with an oracle recheck. The result is immutable Parquet
   plus a manifest.
5. **Train.** A dummy baseline, two regularized logistic regressions and a
   small gradient-boosting model are trained. Preprocessing is fitted on the
   training split only. Selection uses validation PR-AUC, and the test split
   is evaluated once. The selected model is packaged as a checksummed
   bundle.
6. **Release.** Six gates run, then promotion is a compare-and-set of the
   deployment pointer. Rollback switches back to the previous retained,
   compatible bundle.
7. **Materialize.** The same retrieval SQL runs with one observation per
   entity at `t = k = as_of`. Rows go to a staging generation, are verified,
   and are published by moving the `current` pointer.
8. **Serve.** Each request resolves the active bundle and the current
   generation once, reads every entity from that one generation, checks
   compatibility and freshness, and applies the frozen scikit-learn
   pipeline.
9. **Monitor.** The current generation is compared with a reference profile
   frozen from a dataset split.

## Identities

Identifiers are derived from content, so re-running the same work gives the
same id. A retry is either a no-op or a conflict, never a duplicate.

| object | id derived from |
|---|---|
| snapshot | order-independent set fingerprint of all event-revision content hashes |
| feature set version | `name@vN`; its fingerprint covers semantics and the source schema |
| dataset | dataset kind, feature set fingerprint, snapshot, observation and label digests, training cutoff, split policy |
| training run / bundle | dataset, candidates and settings; the bundle id includes a digest of the selected model's test predictions |
| generation | feature set fingerprint, snapshot id, `as_of`, transform version |
| pipeline run / task | pipeline name and parameters; Merkle task keys over inputs and upstream keys |

## Authority and consistency

- **Metadata.** The registry is authoritative for metadata. The online
  store's `current` pointer is authoritative for what is served.
- **No cross-database transaction.** A crash after the online publish but
  before the registry update leaves the generation `staged` in the registry
  while it already serves. A retry of the same materialization, or
  `featureops online reconcile`, repairs this, and both record
  `materialize.publish_recovered` in the audit log.
- **Concurrency.** Exactly one writer process per workspace, enforced by an
  OS byte-range lock that is released if the process dies. The lock is
  re-entrant per thread inside a process. Readers never lock. SQLite runs in
  WAL mode, and an online read happens inside one read transaction, so a
  request never mixes two generations.
- **Determinism.** Floating-point aggregates are computed in `event_id`
  order. The demo replays bitwise across processes: dataset bytes, model
  predictions and checksums. A test asserts this.

## Feature definitions and registry

A feature set binds one entity to one source and lists features built from a
small set of trusted transforms:

- `count`
- `distinct_count`
- `sum`
- `mean`
- `min`
- `max`
- `latest`
- `recency`
- `ratio`

Each feature can also have filters and a missing-value policy. There is no
arbitrary code: each transform compiles to parameterized SQL and to an
independent Python oracle.

```yaml
name: customer_activity
version: 1
entity: customer
source: customer_events
ttl: 36h                 # serving freshness bound
window_upper: inclusive  # windows are (t - window, t]
features:
  - name: spend_sum_30d
    transform: sum
    field: amount
    window: 30d
    filters: [{field: event_type, op: eq, value: purchase}]
    dtype: float64
  - name: last_channel
    transform: latest
    field: channel
    window: 30d
    dtype: string
    missing: {policy: default, value: unknown}
```

`featureops registry diff` classifies the change between two versions:

| class | when | registration |
|---|---|---|
| identical | no change | no-op |
| additive | only added features | allowed |
| semantic | changed windows, filters, transforms, TTL, `window_upper` or source schema version | allowed as a new version |
| breaking | a removed feature, a dtype change, or a different entity or source | refused unless explicitly allowed |

Re-registering an existing version with different content is always a
conflict.

## Model bundles and release

A bundle contains:

- the fitted scikit-learn `Pipeline`, with preprocessing frozen inside it;
- its SHA-256;
- the library versions it was trained with;
- the feature set version, fingerprint and feature order;
- the decision threshold;
- the stale and missing-entity policies;
- references to the run and the dataset.

Release states are `candidate`, then `validated`, then `active`, then
`archived`.

**Gates.** A candidate is promoted only after all six gates pass:

1. artifact integrity;
2. feature compatibility with the registered set and the current generation;
3. a passed leakage audit on a point-in-time dataset (not a negative
   control);
4. offline/online parity on a fixed sample of entities;
5. a validation metric above the dummy baseline (a demo threshold, not a
   quality guarantee);
6. an inference smoke test through the online path.

Drift never triggers retraining or promotion: release is a manual decision
([ADR 0008](adr/0008-manual-release-gate.md)).

**Trust in pickles.** Model files are joblib pickles, which can execute code
when loaded. They are loaded only from the workspace artifact directory, and
only after their checksum and library version are verified. There is no
model upload and no loading of user-supplied pickles. See
[SECURITY.md](../SECURITY.md).

## Further reading

- [Temporal semantics](temporal-semantics.md): clocks, visibility, windows,
  watermark, TTL.
- [Pipelines and backfills](pipelines.md).
- [Monitoring](monitoring.md).
- [Reliability](reliability.md): failure injection, integrity, timeline.
- [API](api.md).
- [Runbooks](runbooks.md).
- [Deployment and CI](deployment.md).
- [Benchmarks](benchmarks.md).
- [Architecture decision records](adr/README.md).
