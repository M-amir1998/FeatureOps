# Changelog

All notable changes are recorded here. Entries describe implemented and
tested behavior only.

## [Unreleased]

## [0.1.0] - 2026-12-12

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
- Snapshot availability watermark and `late_rows`; materialization defaults
  to, and is bounded by, the watermark; dataset builds refuse cutoffs past it.
- Native thread pools for training/inference are capped (`limits.cpu_threads`,
  default 2); near-tie model selection prefers the simpler model; bundle
  identity includes a test-prediction digest.

- Durable local pipeline runner with resumable runs, opt-in verified reuse
  and transient-only retries; `refresh`/`train` pipelines; chunked resumable
  backfills with dry-run; `featureops pipeline` and `featureops backfill`.
- Writer lock is re-entrant per path and thread across lock objects.
- Monitoring: frozen reference profiles with a warm-up truncation guard;
  freshness, source, quality and drift checks; static JSON/Markdown/HTML
  reports; `featureops monitor reference|run`; optional `monitor` task in the
  refresh pipeline; demo week 3 shows a clean no-shift control and alerts on
  the injected drift.
- Atomic renames retry briefly on Windows `PermissionError` (observed once
  on the dev host during a demo run; the handle holder was not identified).

- Reliability: failure-injection matrix (raise and kill modes) proving
  crash-then-recover converges to clean-run identities; `featureops verify`
  workspace integrity scan; `featureops timeline` incident timeline from the
  audit log, online switch log and pipeline tasks (inferred rows labelled);
  `featureops online reconcile`; free-space guard (`insufficient_disk`, exit
  13) before snapshot, dataset and backfill writes; resubmitting a succeeded
  run re-verifies its outputs and repairs damaged derived ones
  (`pipeline.repair`); security test suite; docs/reliability.md.

- docs/roadmap.md: designs and test plans for the optional Redis, MLflow and
  Airflow adapters (roadmap only; not implemented).

- Benchmarks: `featureops bench run` runs synthetic profiles in separate
  processes and throwaway workspaces and records environment (commit, CPU
  clock and load, packages), metrics JSON/CSV, a Markdown report and SVG
  charts. First committed run (small, medium; 3 repeats) in
  `results/bench/`, method and findings in docs/benchmarks.md.

- CI and deployment profiles: `scripts/ci.py` runs the CI stages locally
  (toolchain, format, lint, typecheck, core and integration tests, demo,
  demo invariant gates, packaging smoke with the demo run from the installed
  wheel, secret/dependency/licence scan; optional service, Airflow,
  benchmark, image and docs stages, reporting SKIP when unavailable). A
  declarative Jenkinsfile calls the same stages (written, not run on a
  controller). Non-root multi-stage Dockerfile and compose `core` and
  `monitoring` (Prometheus) profiles with loopback-only ports, read-only root
  filesystem and resource caps (written, not built). docs/deployment.md.
- `scripts/precommit_check.py --all` scans every tracked file.

- Documentation: README with quickstart, measured demo and benchmark
  numbers, status and limitations; docs/architecture.md, eight ADRs,
  docs/api.md, docs/runbooks.md (ten incidents), docs/interview-guide.md
  (twenty questions mapped to code and tests, five walkthroughs run on the
  dev host), SECURITY.md with a threat model, CONTRIBUTING.md; monitoring
  score interpretation and end-to-end missing-value handling.
- `scripts/render_assets.py` regenerates the README figures (architecture,
  point-in-time fixture, lineage, drift) from a fresh demo run and records
  in docs/assets/manifest.json whether each one is measured or conceptual.
- `demo run` records `serve_clock_at` in its summary and prints the matching
  `featureops serve --clock-at` command; an e2e test serves at that clock.

### Security
- The API body limit only checked `Content-Length`; a chunked body bypassed
  it. It now uses FastAPI's byte-counting `max_body_size`.
- A non-ASCII `Authorization` header raised a server error (500) in token
  comparison; tokens are now compared as bytes (401).
- Manifest path checks now refuse NUL bytes.
- YAML loading refuses anchors/aliases, and YAML errors are typed and no
  longer include absolute paths.

### Fixed
- The README serve example used `--clock-at 2026-02-23T07:00:00Z`, which is
  before the demo's last generation and was rejected as time travel. The
  README, compose file and docs now use the clock the demo prints.
- `tzdata` was not a declared dependency. On Windows, where Python's
  `zoneinfo` has no system time-zone database, pyarrow's timezone handling
  needs it; it was present on the dev host only because the optional `viz`
  extra pulled it in. A fresh `uv sync --frozen` on Windows therefore failed
  18 core tests. Found by the local CI `toolchain` stage, which removes
  packages that are not in the lock. Commits before this fix did not install
  cleanly from the lock on Windows.
- File pruning by event time could hide a higher revision stored in another
  month's file, letting a superseded revision count again (point-in-time
  bug). Revision visibility now scans all snapshot files; oracle fixtures now
  straddle a month boundary, ingest in several batches and retrieve one
  observation per batch.
- Parallel DuckDB `sum`/`mean` produced last-bit differences between runs,
  which changed model selection; aggregation order is now deterministic and
  the demo replays bitwise (dataset bytes, predictions, model checksum)
  across processes.
- A generation could be materialized at an `as_of` ahead of the ingested
  data; see the watermark entry above.
- `demo run` on a finished workspace without `--reset` now fails fast.
- Pipeline resume trusted a stored task row even if its key no longer
  matched the recomputed key; such rows are now reset and re-executed.
- Cross-run task reuse applied to tasks without a `verify` hook; reuse now
  requires a hook that accepts the recorded output.
- The train pipeline's identity depended on the observations file path; it
  now uses the file digest only.
- A monitor `row_count` check on a window smaller than `min_sample_size`
  reported ok; it now warns.
- A crash between the online publish and the registry update left no audit
  event for that publish; the repair (retry or reconcile) now records
  `materialize.publish_recovered`, and a normal publish writes status and
  audit event in one transaction.
