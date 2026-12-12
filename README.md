# FeatureOps

A CPU-first MLOps feature platform:

- point-in-time correct training datasets;
- offline and online feature stores that share one feature definition;
- versioned feature sets;
- model release with gates and rollback;
- lineage, drift monitoring and crash-safe pipelines.

It runs on one laptop without services, GPUs or cloud accounts. **All data in
this repository is synthetic.**

> **Status:** version `0.1.0`. Everything below is tested
> locally on Windows 11 unless marked otherwise. Linux is untested. The
> Jenkinsfile, Dockerfile and compose file are written but have never been
> run. See [PROJECT_STATUS.md](PROJECT_STATUS.md) for the per-milestone
> status.

![Conceptual architecture: event snapshots and one feature definition feed an offline point-in-time join for training and an online materialization for serving](docs/assets/architecture.svg)

## Why

Most feature pipelines join on event time. That still leaks: events arrive
late and get corrected, so a value with an event time before the prediction
may only have become *known* after it. FeatureOps keeps two timestamps on
every event and tests its SQL against an independent oracle. It also checks
every training set with a leakage audit, and serves online values computed
by the same query that built the training data.

## Quickstart

Requires [uv](https://docs.astral.sh/uv/). uv installs Python 3.12 if
needed.

```bash
uv sync --frozen
uv run featureops doctor
uv run featureops demo run --reset
```

The demo runs the whole lifecycle on synthetic data:

- ingest late and corrected events;
- register a feature set;
- build an audited dataset;
- train four CPU model candidates: a prior baseline, two logistic
  regressions and gradient-boosted trees;
- release through the gates;
- materialize, serve, roll back, inject drift and monitor.

It took 16 s on the dev laptop. It writes only to `.featureops/demo/`
(gitignored), and `--reset` refuses a directory without the demo's marker
file.

The demo runs on a simulated clock and prints the serve command at the end.
Serve the released model on localhost:

```bash
uv run featureops serve --clock-at 2026-03-02T07:00:00Z
```

Then, in a second terminal:

```bash
curl -s -X POST http://127.0.0.1:8765/v1/predict \
  -H "content-type: application/json" -d '{"entities":[{"key":["c00001"]}]}'
```

```powershell
# Windows PowerShell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8765/v1/predict `
  -ContentType application/json -Body '{"entities":[{"key":["c00001"]}]}'
```

The response names everything needed to reproduce the prediction: bundle,
model, feature set version, generation and its `as_of`, feature age, and
deployment sequence. The full response is in [docs/api.md](docs/api.md).
Serving with a clock before the last generation's `as_of` is rejected as time
travel. Serving more than 36 h after it is rejected as stale.

Explore further:

```bash
uv run featureops lineage show bnd_aaff77c2621c9eae   # manifests behind the bundle
uv run featureops timeline                           # ordered audit trail
uv run featureops verify                             # re-hash every artifact
uv run python scripts/ci.py --list                   # local CI stages
```

## Point-in-time semantics

![Hand-written fixture: four events and one correction for one customer; the late event, the event after the prediction time and the late correction are excluded](docs/assets/point_in_time.svg)

For an observation with prediction time `t` and cutoff `k <= t`, an event
revision is visible only if `available_at <= k`. The highest visible
revision wins. A window of length `w` covers `(t - w, t]`. The figure draws a
hand-written oracle fixture. Three things are excluded: an event that became
available after the cutoff, an event after `t`, and a correction known only
after the cutoff. Full rules:
[docs/temporal-semantics.md](docs/temporal-semantics.md).

## What the demo measured

Synthetic task: will a customer purchase in the next 24 h? There are 1,000
customers over 56 days, with seed 20261212. The numbers come from
`.featureops/demo/results/demo/summary.json`, produced by `demo run`.

| check | result |
|---|---|
| training dataset `ds_a532da91965c849e` | 8,731 rows; leakage audit passed: 0 rows using future or unavailable events, 0 / 200 oracle re-check mismatches, 72 h split gaps |
| selected model `logreg_a10`, test split (n = 2,112, prevalence 0.084) | PR-AUC 0.283 (prior baseline 0.084), ROC-AUC 0.761, Brier 0.070 |
| negative control: latest-values join | audit **failed**: 7,968 rows used future events; test PR-AUC 0.201, *not valid* |
| negative control: label-window join | audit **failed**: 3,162 rows used future events; test PR-AUC 0.867, *not valid* |
| offline/online parity, generation `gen_728943c76f3bf10c` | 998 entities, 12,974 values, 0 mismatches |
| release gates for bundle `bnd_aaff77c2621c9eae` | 6 of 6 passed |
| model rollback | promoted the HGB bundle, served it, rolled back, and served the original bundle again |
| online rollback drill | serving an old generation at a later clock is refused as `stale_feature` |
| drift monitoring | no-shift control `ok`; after injected drift, 2 alerts, only on the shifted features |
| replay | a second process reproduces the dataset bytes, model checksum and predictions bit for bit |

The two leaky controls show why the audit, not the metric, is the detector.
One inflates PR-AUC to 0.867; the other *lowers* it to 0.201.

![Lineage of the released bundle: snapshots, feature set, dataset, run, bundle, deployment and online generations](docs/assets/lineage.svg)

![Drift after injection: PSI and TVD per feature against warn and alert thresholds; only max_cart_value_7d and last_channel cross the alert line](docs/assets/drift.svg)

## Benchmarks

These numbers are from one benchmark run on the dev laptop (synthetic data;
other applications used about 71% of the CPU). Full tables and method:
[docs/benchmarks.md](docs/benchmarks.md) and
[results/bench/bench_20261212T151232Z](results/bench/bench_20261212T151232Z/report.md).

| profile | events | point-in-time retrieval, median | SQL vs oracle | in-process predict p50, 1 / 100 entities | HTTP predict p50 / p99, 1 client |
|---|---|---|---|---|---|
| small | 18,945 | 0.87 s for 4,247 observations | 0 / 3,900 values differ | 48 / 56 ms | 59 / 136 ms |
| medium | 97,346 | 2.72 s for 21,665 observations | not run | 49 / 52 ms | 58 / 130 ms |

The large profile was not run because free disk was below 20 GiB.

## Guarantees and how they are tested

These guarantees hold for recorded timestamps, with one writer per
workspace. The assumptions behind them are listed in the next section.

| guarantee | evidence |
|---|---|
| point-in-time correctness | SQL compared with an independent Python oracle on 80 randomized cases plus hand-written fixtures; 3 deliberately injected SQL bugs were caught |
| leakage checked on every training set | per-dataset audit (provenance, oracle re-check, label cutoff, split gaps); two leaky negative controls must fail it |
| offline/online consistency | materialization reuses the retrieval SQL; parity is a release gate |
| atomic online updates | staged generations published by compare-and-set; one generation per request; crash tests |
| reproducibility | content-addressed immutable artifacts; cross-process bitwise replay test |
| crash safety | 10 in-process failpoints and 7 killed-process cases converge to clean-run identities |
| safe release | 6 gates, compare-and-set promotion, audited rollback, concurrent predictions during release |

## Correctness assumptions

- **Recorded availability is trusted.** The platform enforces the
  `available_at` that a source records; it cannot tell when a source
  back-dates it. A real source must document how `available_at` is
  produced. The synthetic generator models availability explicitly:
  nightly uploads, late arrivals and delayed corrections.
- **Timestamps are timezone-aware UTC.** Naive timestamps are rejected;
  other offsets are converted.
- **One specification, two implementations.** The SQL and the oracle
  implement the same written rules
  ([temporal-semantics.md](docs/temporal-semantics.md)). Comparing them
  catches implementation errors, not an error in the rules.
- **The audit is evidence, not proof.** It counts the provenance of every
  row and re-checks a sample against the oracle (200 rows in the demo).
  It does not prove that leakage is impossible for arbitrary inputs.

## Project status

| area | status |
|---|---|
| core platform, milestones 1–11 | tested locally |
| benchmarks, small and medium profiles | tested locally |
| local CI (`scripts/ci.py`, 10 required stages) | tested locally: one uninterrupted `--all` run in a fresh clone of the 0.1.0 commit passed every required stage; 236 tests passed |
| Jenkinsfile | written, never run on a Jenkins controller or on Linux |
| Dockerfile, compose `core`/`monitoring` profiles | written, not built or started; statically checked |
| Redis, MLflow and Airflow adapters | roadmap, not implemented ([docs/roadmap.md](docs/roadmap.md)) |
| anything deployed | nothing is deployed |

## Limitations

- One machine and one writer process. The stores are SQLite and the
  datasets are Parquet. This is not a distributed system.
- Synthetic data only; the model metrics show the platform works, not that
  the model is good.
- Model bundles contain pickles and are trusted local files. A checksum
  guards integrity, not authenticity.
- No authentication by default. Serving binds to loopback; a token is
  required for non-loopback binds.
- Developed and tested on Windows 11 only.

## Security

Report issues as described in [SECURITY.md](SECURITY.md). That file also
contains the threat model, the deployment assumptions and the latest scan
results. Never commit `.env` files, tokens or real data; CI scans tracked
files for them.

## Documentation

| doc | contents |
|---|---|
| [architecture](docs/architecture.md) | components, workspace layout, identities, authority and consistency |
| [temporal semantics](docs/temporal-semantics.md) | the clocks, visibility rules, windows, missing values |
| [API and CLI](docs/api.md) | HTTP endpoints, errors, CLI commands and exit codes |
| [pipelines](docs/pipelines.md) | DAG runner, refresh and train pipelines, backfills |
| [monitoring](docs/monitoring.md) | reference profiles, drift scores, reports |
| [reliability](docs/reliability.md) | failure model, failpoints, recovery, verification |
| [runbooks](docs/runbooks.md) | step-by-step responses to common incidents |
| [benchmarks](docs/benchmarks.md) | method and results |
| [deployment and CI](docs/deployment.md) | local CI stages, Jenkinsfile, Docker, compose |
| [ADRs](docs/adr/README.md) | key design decisions |
| [interview guide](docs/interview-guide.md) | questions mapped to code and tests, hands-on walkthroughs |
| [roadmap](docs/roadmap.md) | adapters and work not yet done |
| [contributing](CONTRIBUTING.md) | development setup and checks |
| [changelog](CHANGELOG.md) | changes per milestone |

## References

- Point-in-time joins: [Feast concepts](https://docs.feast.dev/getting-started/concepts/point-in-time-joins)
  (background only; FeatureOps does not use or copy Feast).
- Leakage and validation: scikit-learn
  [common pitfalls](https://scikit-learn.org/stable/common_pitfalls.html) and
  [cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html).
- Storage and query: [DuckDB](https://duckdb.org/docs/stable/),
  [Apache Parquet](https://parquet.apache.org/docs/),
  [Apache Arrow](https://arrow.apache.org/docs/),
  [SQLite WAL](https://www.sqlite.org/wal.html).
- Serving and tooling: [FastAPI](https://fastapi.tiangolo.com/),
  [uv](https://docs.astral.sh/uv/),
  [Jenkins pipeline syntax](https://www.jenkins.io/doc/book/pipeline/syntax/),
  [Compose profiles](https://docs.docker.com/compose/how-tos/profiles/),
  [Prometheus configuration](https://prometheus.io/docs/prometheus/latest/configuration/configuration/).
- Roadmap adapters: [Redis transactions](https://redis.io/docs/latest/develop/using-commands/transactions/),
  [MLflow model registry](https://mlflow.org/docs/latest/ml/model-registry/),
  [Airflow DAGs](https://airflow.apache.org/docs/apache-airflow/stable/core-concepts/dags.html).

## License

MIT. See [LICENSE](LICENSE).
