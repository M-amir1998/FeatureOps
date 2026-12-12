# Roadmap: optional service adapters (milestones 12-14)

Status of every item on this page: **roadmap**. Nothing here is implemented
or tested, and no part of FeatureOps depends on it. The core profile (Python,
DuckDB/Parquet, SQLite registry and online store, scikit-learn, FastAPI,
CLI) is complete without these adapters.

Why deferred: on the development host the Docker daemon is not running, so
Redis, MLflow and Airflow cannot be exercised against real services. Free
disk is also close to the 20 GiB warning threshold. The project rule is to
add an adapter only together with tests that ran against the real service.

## 12. Redis online store adapter

**Goal:** a second implementation of the online store contract that the
SQLite adapter (`featureops.online.store.SQLiteOnlineStore`) already
satisfies, for lower-latency reads in a service profile.

**Contract to implement** (same signatures and error types as the SQLite
adapter):

* `begin_generation`, `write_batch`, `verify_generation`;
* `publish(expected_rows, expected_checksum, expected_current)`, a
  compare-and-set on the current-generation pointer;
* `rollback`, `current`, `get_features` (one pinned generation per
  request), `list_generations`, `switch_log`, `prune`.

**Design:**

* keys are namespaced `fo:{feature_set_version}:{generation_id}:{entity_key}`,
  and staged writes go into the generation's namespace;
* a per-generation manifest hash records the expected count and checksum;
  `verify_generation` re-reads it with bounded `SCAN`;
* the pointer switch is a Lua script or `WATCH`/`MULTI` that checks the
  expected current value. The registry stays the authority, and the switch is
  recoverable through the existing `online reconcile` path; there is no claim
  of atomicity across Redis and SQLite;
* readers resolve the generation once and read only that namespace;
  retention keeps the previous generation for rollback;
* cleanup uses bounded `SCAN` on its own prefix only. It never calls
  `KEYS`, `FLUSHDB` or `FLUSHALL`;
* no per-key TTL: freshness is checked against `as_of` and the feature set
  TTL exactly as today, so a TTL can never expire part of a generation;
* Redis holds derived state, rebuildable from pinned snapshots with
  `featureops materialize`;
* single writer only. Multi-instance writers would need fencing and remain
  unsupported.

**Test plan:**

* run the existing online-store contract tests, parametrized over
  SQLite and Redis (Docker or Testcontainers, opt-in marker);
* failure before the pointer switch;
* Redis restart with the persistence setting chosen, documenting what
  survives;
* rebuild from snapshots;
* stale and incompatible versions;
* batch reads at the size limit.

If Redis is unavailable, the suite reports the tests as skipped, never as
passed.

## 13. MLflow tracking and metadata adapters

**Goal:** mirror training runs and bundles into MLflow for browsing,
without making MLflow a second source of truth.

**Design:**

* the registry (SQLite) remains authoritative for datasets, runs, bundles,
  deployments and lineage;
* an optional `featureops model export-mlflow <run_id>` would log
  parameters, metrics, the artifact and FeatureOps ids (dataset id, snapshot
  id, feature-set fingerprint, bundle id) as tags to a local file or SQLite
  tracking URI;
* it is one-way: promotions, rollbacks and gates are never read back from
  MLflow;
* PostgreSQL is not planned: a single-writer local registry does not need
  it.

**Test plan:**

* log to a temporary local tracking store;
* read the run back through the MLflow client and compare metrics, tags
  and the artifact checksum;
* check that a second export of the same run is idempotent.

## 14. Airflow DAG adapter

**Goal:** schedule the existing pipelines without moving logic into Airflow.

**Design:**

* one DAG file that imports nothing heavy at parse time;
* each task shells out to the CLI (`featureops pipeline run refresh ...`,
  `featureops monitor run ...`), so retries, idempotency and state stay in
  the FeatureOps runner (`docs/pipelines.md`);
* explicit `data_interval`, `max_active_runs=1`, task timeouts and
  bounded retries;
* Airflow task state is not lineage: the registry still records runs.

**Test plan:**

* DAG import test in an isolated environment;
* a `dags test` run against a synthetic workspace;
* a separately labelled status if a local scheduler actually runs it.
  "Imports cleanly" and "ran under a scheduler" are distinct claims.

## Re-evaluation trigger

Revisit when the Docker daemon is available on the host and at least about
10 GiB above the 20 GiB disk threshold is free. Each adapter ships in its own
commit with its own tests and a status line in `PROJECT_STATUS.md`.
