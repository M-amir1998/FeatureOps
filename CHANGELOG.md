# Changelog

All notable changes are recorded here. Entries describe implemented and
tested behavior only.

## [Unreleased]

### Added
- Project bootstrap: uv-locked Python 3.12 environment, package skeleton,
  validated YAML config, UTC/duration utilities, canonical hashing, workspace
  path policy, single-writer lock, `featureops doctor`, local CI script and
  pre-commit privacy checks.
- Typed contracts: entities with unambiguous composite key encoding, source
  event and observation schemas, vectorized event validation.
- Immutable Parquet source snapshots with staged publish, CAS head pointer,
  conflict quarantine and crash recovery.
- Feature definition DSL (count, distinct_count, sum, mean, min, max, latest,
  recency, ratio), registry with fingerprints and compatibility classes.
- Point-in-time historical retrieval in DuckDB with an independent Python
  oracle and leakage audit.
- SQLite online store with atomic generation publish, rollback, retention;
  materializer reusing historical SQL; offline/online parity checks.
- Training datasets with label eligibility and embargoed temporal splits,
  CPU models, immutable runs, checksummed bundles, negative controls.
- Release gates, promotion/rollback, prediction service, FastAPI API,
  lineage graph and an end-to-end `featureops demo run`.
