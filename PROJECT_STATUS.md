# Project status

Status legend: **planned** · **implemented** · **tested locally** · **tested in service profile** · **deployed**.

| Milestone | Status | Notes |
|---|---|---|
| 1. Bootstrap (toolchain, lock, CI script, config, doctor) | tested locally | Python 3.12 via uv, `uv.lock` committed |
| 2. Contracts (entities, timestamps, schemas) | tested locally | composite keys, length-prefixed typed encoding, event/observation validation |
| 3. Ingest + immutable source snapshots | tested locally | staged segments, set-fingerprint snapshot IDs, CAS head pointer, crash/kill recovery, quarantine |
| 4. Feature registry + DSL + lineage | tested locally | 9 transforms, filters, ratio dependency graph, fingerprints, additive/semantic/breaking classification, CLI |
| 5. Point-in-time historical retrieval + oracle | tested locally | SQL vs independent oracle on 80 randomized grid cases (as_known/as_revised x inclusive/exclusive; month-straddling, multi-batch, plus one-observation-per-batch pruning variant), mutation + pinned-snapshot + row-order tests, leaky-join negative control; 3 injected SQL bugs all caught; pruning-hides-correction bug found in review and fixed |
| 6. Local online store + generation publish | tested locally | staged generations, verified CAS publish, no-backwards guard, rollback, retention, crash at 3 failpoints, concurrent reader, parity incl. buggy-generation negative control; `as_of` bounded by snapshot availability watermark, watermark invariant test |
| 7. Training datasets + CPU models + bundles | tested locally | label eligibility, 48h-embargo temporal split, leakage audit incl. oracle re-check, 2 negative controls (latest-values, label-window), dummy/logreg/HGB, immutable runs + checksummed bundles |
| 8. Serving, promotion, rollback (P0 gate) | tested locally | 6 release gates, CAS promote/rollback, prediction service + FastAPI (live loopback check), lineage, `demo run` end-to-end + cross-process bitwise replay test. **P0 vertical slice complete** |
| 9. Pipelines + backfills | tested locally | durable DAG runner (registry-backed task state, Merkle task keys, deterministic run ids, transient-only bounded retries, upstream_failed, resume after simulated crash and after a killed subprocess, task-key check on resume, opt-in cross-run reuse via verify hooks); `refresh` and `train` pipelines (train tested end to end via API and CLI, identity by observations digest); chunked resumable backfills (as_known/as_revised, watermark-bounded, atomic chunk files, dry-run estimate, online pointer untouched); CLI `pipeline run/status/resume/list`, `backfill run [--dry-run]` |
| 10. Monitoring (quality, freshness, drift) | tested locally | frozen reference profiles (inverted-CDF bins, category sets, null rates) with warm-up truncation guard; freshness (generation age, watermark lag, watermark violations), source (late ratio, corrections, quarantine), quality and drift (PSI, TVD/JS, null-rate delta) checks with `insufficient_data` (a current window below `min_sample_size` cannot report ok); static HTML/MD/JSON reports; `monitor` CLI + refresh-pipeline task; no-shift control (ok) and injected drift (alerts only on shifted features) in tests and demo |
| 11. Reliability / failure injection | tested locally | failure matrix over 10 failpoints (in-process raise) and 7 kill-mode subprocess cases: crash then recover converges to clean-run identities with no leftovers; corrupted-artifact detection (`featureops verify`) and consumer checks for snapshot files, datasets, models, bundles, backfill chunks, online rows, SQLite stores; resubmitted succeeded runs re-verify outputs and repair derived ones; free-space guard before artifact writes; security tests (path policy, untrusted pickles, YAML, identifiers, bound literals, chunked body limit, auth, bind policy); `featureops timeline` with labelled inferences; `online reconcile` CLI. See docs/reliability.md |
| 12. Redis adapter | roadmap | not implemented or tested (Docker daemon not running on dev host); design and test plan in docs/roadmap.md |
| 13. MLflow / metadata adapters | roadmap | not implemented; one-way export design (registry stays authoritative) in docs/roadmap.md |
| 14. Airflow DAG adapter | roadmap | not implemented; CLI-wrapping DAG design and import/scheduler test plan in docs/roadmap.md |
| 15. Benchmarks | tested locally | `featureops bench run`: small and medium profiles measured (3 repeats, synthetic) at commit `1e41976` on a clean tree; SQL vs oracle 0/3,900 mismatches, leaky join 299/300 future rows, parity 0 mismatches, loopback HTTP p50/p99 and req/s at 1/4/8 clients, peak RSS; large profile (about 500k events, estimated) not run because free disk was below 20 GiB. Results in `results/bench/bench_20261212T151232Z/`, method in docs/benchmarks.md |
| 16. Jenkinsfile + deployment profiles | local CI tested locally; Jenkinsfile, Dockerfile and compose written, not executed | `scripts/ci.py` runs 10 required and 5 optional stages; on 2026-12-12 (Windows, stage-by-stage invocations on the M16 tree) all required stages passed, `bench` and `docs` passed, `services`/`airflow` SKIP (no adapter), `image` SKIP (no Docker daemon). The package stage installs the wheel with locked versions into a clean venv and runs the demo from it. Jenkinsfile: each stage calls `scripts/ci.py --stage <name>` (unit test keeps them in step); never run on a Jenkins controller or on Linux. Dockerfile (non-root, multi-stage) and compose `core`/`monitoring` profiles: not built or started; statically checked. `serve` on an empty workspace answers `/healthz` 200 and `/readyz` 503. See docs/deployment.md |
| 17. Docs + README visuals | tested locally | README rewritten with numbers taken from the demo summary and the committed benchmark run; four figures generated by `scripts/render_assets.py` from a fresh demo run (lineage and drift measured, architecture and point-in-time conceptual; recorded in docs/assets/manifest.json), checked in light and dark colour schemes; architecture, 8 ADRs, API, 10 runbooks, interview guide (5 walkthroughs run on the dev host), SECURITY.md, CONTRIBUTING.md. README quickstart run as written, including serve and predict; local CI `docs` stage checks relative links and asset entries; external reference URLs checked (HTTP 200) on 2026-12-12 |
| 18. Release readiness | tested locally | Version 0.1.0 (commit `4e29b6b`). On 2026-12-12 a fresh clone of that commit from origin ran `uv sync --frozen` and then one uninterrupted `uv run python scripts/ci.py --all` on Windows 11, 10 min 28 s in total. The CI summary records that commit with `dirty: false`. All 10 required stages passed. JUnit XML: 236 tests, 0 failures, 0 errors, 0 skipped (core 130, integration 103, e2e 3; the service suite collected none). Optional stages: `bench` and `docs` passed; `services`/`airflow` SKIP (adapters are roadmap); `image` SKIP (no Docker daemon). The wheel `featureops-0.1.0-py3-none-any.whl` installed with locked versions into a clean venv and ran the demo. Demo ids quoted in the docs match the clone's demo output. README quickstart and interview walkthrough A were run as written. Tag `v0.1.0` is on the docs-only commit that records this row. Not done: a Jenkins controller run, a Docker build, any Linux run |

## Environment observed (dev host)

- Windows 11, Intel i5-1335U (12 logical CPUs), 15.6 GB RAM, no GPU.
- Python 3.12.13 (uv-managed, isolated venv), uv 0.11.
- Free disk on system volume at bootstrap: ~22 GiB (warning threshold 20 GiB) — demo data kept small.
- Free disk at M15 (2026-12-12): 19.7 GiB, at M16 18.9 GiB, at M18 18.8 GiB (below the 20 GiB warning threshold); large benchmark profile skipped, nothing outside the project deleted. Project-owned usage is small (`.featureops` 15 MB, pytest temp 62 MB).
- Background CPU load from other applications: 50-70% during M11 tests and the M15 benchmark run (recorded in the benchmark manifest).
- Docker installed, daemon not running; no Redis/PostgreSQL/Airflow/MLflow services used.

## Security and dependency scans (2026-12-12, local CI `scan` stage, fresh-clone release run)

- Tracked-file scan (`scripts/precommit_check.py --all`): no forbidden file types, oversized files, private paths or credential patterns.
- pip-audit (fetched with `uvx`) over the 32 locked runtime packages: no known vulnerabilities.
- Gitleaks: not installed on the dev host, so not run.
- Licence inventory of runtime dependencies: all permissive (MIT, BSD, Apache-2.0, ISC, PSF, 0BSD/Zlib/CC0 in numpy); no strong copyleft.
- Scans do not guarantee security; see the threat model (M17).

## Last validated commands

```
git clone <origin> && cd FeatureOps          # fresh clone of 4e29b6b
uv sync --frozen
uv run python scripts/ci.py --all            # one uninterrupted run, results in row 18
uv run featureops demo run --reset           # README quickstart, then serve + predict
```
