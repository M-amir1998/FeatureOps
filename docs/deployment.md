# Deployment profiles and CI

FeatureOps runs as a single Python process. Docker, Jenkins and every other
service are optional. This page explains how to run it and how CI checks it,
and it states exactly what has and has not been executed.

## Status

| piece | status | evidence |
|---|---|---|
| Core profile (CLI, local stores, FastAPI on loopback) | tested locally | full test suite, `featureops demo run`, benchmarks |
| Local CI (`scripts/ci.py`) | tested locally | required and optional stages run on the dev host (see [Local CI](#local-ci)) |
| Jenkinsfile | written, **not run on a Jenkins controller** | each stage calls a local CI stage that was run locally; the Jenkinsfile has not been checked by Jenkins's declarative linter |
| Dockerfile | written, **not built** | Docker daemon not running on the dev host; `tests/unit/test_ci_script.py` checks non-root user, healthcheck and ignore rules statically |
| `compose.yaml`: `core` and `monitoring` profiles | written, **not started** | same; checked statically for loopback-only ports, profiles, resource caps and hardening |
| Redis, MLflow and Airflow compose profiles | not written | they come with their adapters ([roadmap.md](roadmap.md)) |
| Kubernetes / Helm | not written | see [Kubernetes](#kubernetes) |

Nothing has been deployed anywhere.

## Profiles

| profile | what runs | needs |
|---|---|---|
| core | `featureops` CLI and `featureops serve` on 127.0.0.1 | Python 3.11-3.12 and uv |
| container | the API in a non-root container, workspace in a named volume | Docker and Docker Compose v2 |
| monitoring | Prometheus scraping the API's `/metrics` | the container profile |

The core profile needs nothing else:

```bash
uv sync --frozen
uv run featureops demo run --reset
uv run featureops serve --clock-at 2026-02-23T07:00:00Z   # demo data is dated; serve at the demo's "now"
```

To build a package without uploading it anywhere:

```bash
uv build              # dist/featureops-<version>.tar.gz and .whl
```

## Local CI

`scripts/ci.py` runs the same stages as the Jenkinsfile, without a Jenkins
controller. Each Jenkins stage calls `scripts/ci.py --stage <name>`, and a
unit test fails if the two lists differ.

```bash
uv run python scripts/ci.py           # required stages, in Jenkins order
uv run python scripts/ci.py --all     # plus the optional stages
uv run python scripts/ci.py --stage gates
uv run python scripts/ci.py --list
```

| stage | required | what it runs |
|---|---|---|
| `toolchain` | yes | `uv --version`, `uv lock --check`, `uv sync --frozen` |
| `format`, `lint` | yes | `ruff format --check`, `ruff check` |
| `typecheck` | yes | `mypy` (strict) |
| `tests-core` | yes | unit, property-based, oracle and security tests |
| `tests-integration` | yes | integration tests, the failure-injection matrix, corruption, disk-guard and timeline tests |
| `demo` | yes | `featureops demo run --reset --json` in its own workspace (`configs/ci.yaml`), `featureops verify`, end-to-end replay tests |
| `gates` | yes | checks the demo summary's invariants; see the list below |
| `package` | yes | `uv build`; checks that the wheel and sdist contain no data files; installs the wheel into a fresh virtualenv with the locked versions as constraints; runs `featureops version` and the full demo from the installed wheel, outside the source tree |
| `scan` | yes | runs four checks; see the list below |
| `services` | no | `pytest -m service`; reports SKIP while no service-profile tests exist |
| `airflow` | no | reports SKIP: the adapter is roadmap |
| `bench` | no | `featureops bench run --profile small --repeats 3` into `reports/bench/` |
| `image` | no | `docker build`, then runs the CLI in the image, then starts the API container read-only and probes `/healthz`; reports SKIP without a Docker daemon |
| `docs` | no | relative links and images in README and docs resolve; `docs/assets/manifest.json` entries exist |

The `gates` stage requires all of the following in the demo summary:

- the dataset leakage audit passed;
- the oracle recheck found 0 mismatches;
- every leaky negative control was caught;
- parity has 0 mismatches;
- the release gates passed;
- model rollback restored the previous bundle;
- serving refused features past their TTL after an online rollback;
- lineage is complete;
- the no-shift monitoring control is `ok`;
- the injected drift raises `alert`.

The `scan` stage runs these checks:

- a secret and private-path scan of all tracked files (`scripts/precommit_check.py --all`);
- `gitleaks`, if it is installed;
- `pip-audit` over the locked runtime requirements, if it can be fetched;
- a licence inventory of the runtime dependencies, which fails on strong
  copyleft.

A stage whose tool or service is missing reports SKIP with the reason. The
run summary lists every stage with its status, duration and note. Reports go
to `reports/`, which git ignores: JUnit XML, `demo.json`, `gates.json`,
`package.json`, `licenses.json`, `pip-audit.json` and `ci-summary.json`.

## Jenkins

The [Jenkinsfile](../Jenkinsfile) is declarative and uses only common
plugins:

- Pipeline;
- Git;
- JUnit;
- Credentials Binding (for one optional stage).

**Agent.** You need a CPU agent with git and
[uv](https://docs.astral.sh/uv/) on the `PATH`. The first build downloads
Python 3.12 and the locked wheels into the uv cache, so it needs PyPI access.
Later builds reuse the cache. Docker is only needed for `BUILD_IMAGE`. Pin
the agent with a label in place of `agent any`.

**Job type.** Use a Multibranch Pipeline that reads `Jenkinsfile` from SCM.
For fork pull requests, set the trust policy so that a fork cannot replace
the Jenkinsfile. Change-request builds never receive credentials: the image
stage is skipped for them.

**Options.**

- `disableConcurrentBuilds()`: the demo workspace has a single writer.
- A 90-minute timeout.
- `buildDiscarder`: keeps 30 builds and the artifacts of 10.

**Parameters.** All default to false, so a plain build runs only the
required stages.

| parameter | stage | note |
|---|---|---|
| `RUN_SERVICE_TESTS` | `services` | SKIP until a service adapter exists |
| `RUN_AIRFLOW_TESTS` | `airflow` | SKIP until the Airflow adapter exists |
| `RUN_BENCHMARKS` | `bench` | about 3 minutes on a laptop CPU |
| `BUILD_IMAGE` | `image` | binds the `featureops-api-token` credential (Secret text) for the container smoke test; not run for change requests |
| `RENDER_DOCS` | `docs` | link and asset checks |

**Resource limits.** The `OMP_NUM_THREADS` and `OPENBLAS_NUM_THREADS`
environment variables are set to 2. `configs/ci.yaml` caps DuckDB at 2
threads and 1 GB. Tests run serially.

**Archived.** JUnit results go to the test report. `reports/*.json`, the
requirements export and any benchmark summaries are archived as build
artifacts.

To run it for the first time:

1. Create the job.
2. Leave every parameter at its default and build.
3. Compare the stage results with a local
   `uv run python scripts/ci.py` on the same commit.

Until that has happened, this project makes no claim about Jenkins
execution.

## Docker

The [Dockerfile](../Dockerfile) has two stages:

1. **Build stage.** Installs the locked dependencies (`uv sync --frozen
   --no-dev`) into `/opt/venv`.
2. **Runtime stage.** Copies in only that venv, `feature_repo/` and
   `configs/docker.yaml`.

The runtime runs as uid 10001, keeps its workspace in the `/data` volume and
has a `/healthz` healthcheck. The base images are pinned to
`python:3.12.13-slim-trixie` and `ghcr.io/astral-sh/uv:0.11.21`; pin them by
digest in your registry. The image contains no data, models or secrets.

```bash
export FEATUREOPS_API_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
docker compose --profile core build
docker compose --profile core run --rm api demo run    # build the demo workspace in the volume
docker compose --profile core up -d                    # API on 127.0.0.1:8765
curl -s http://127.0.0.1:8765/readyz
curl -s -H "Authorization: Bearer $FEATUREOPS_API_TOKEN" \
     -H 'Content-Type: application/json' \
     -d '{"entities": [{"key": ["c00001"]}]}' http://127.0.0.1:8765/v1/predict
```

The `demo run` step needs about 15 seconds on a laptop.

**Why the token is required.** The container binds `0.0.0.0` so that Docker
can publish the port, and `featureops serve` refuses a non-loopback bind
without a token. Compose refuses to start if `FEATUREOPS_API_TOKEN` is unset,
and the port is published on 127.0.0.1 only. The token is never written to a
file in the repository.

**Hardening in `compose.yaml`.**

- Read-only root filesystem, with a 256 MiB tmpfs at `/tmp`.
- `cap_drop: [ALL]` and `no-new-privileges`.
- `mem_limit` 2g, `cpus` 2 and `pids_limit` 256 for the API.
- 512m and 0.5 CPU for Prometheus.
- No restart policy.

**Stopping and cleanup.**

| command | effect |
|---|---|
| `docker compose --profile core --profile monitoring stop` | stops the containers; data kept |
| `docker compose --profile core --profile monitoring down` | removes the containers; **volumes kept** |
| `docker compose down -v` | **destructive**: deletes the `featureops-data` volume (registry, snapshots, models, online store) and the Prometheus data |

`down -v` is never part of a routine stop.

### Monitoring profile

```bash
docker compose --profile core --profile monitoring up -d   # Prometheus on 127.0.0.1:9090
```

Prometheus scrapes `api:8765/metrics` every 15 seconds and keeps 2 days of
data. `/metrics` needs the bearer token, so compose passes the token to
Prometheus as a secret file (`credentials_file`). The API exports these
metrics:

- `featureops_http_requests_total`
- `featureops_http_request_seconds`
- `featureops_predictions_total`
- `featureops_predict_seconds`
- `featureops_predict_errors_total`, labelled `incompatible`, `stale` or
  `missing_entity`
- `featureops_missing_entities_total`
- `featureops_generation_age_seconds`
- `featureops_model_reloads_total`

No Grafana dashboard is included.

### Unverified assumptions

These files have not been run, so the following are still assumptions:

- the `prom/prometheus:v3.5.0` tag;
- compose secrets created from an environment variable, which needs a recent
  Docker Compose v2;
- the Prometheus user being able to read that secret file;
- the demo fitting in the 2 GiB memory limit.

Running `scripts/ci.py --stage image` and the compose commands above checks
the first part of this list.

## Kubernetes

No manifests are provided. A faithful one would need:

- exactly one writer/materializer replica (the workspace has a single
  writer);
- a ReadWriteOnce PersistentVolumeClaim for the workspace;
- CPU and memory requests and limits matching the compose caps;
- readiness on `/readyz`;
- liveness on `/healthz`;
- the API token from a Secret reference;
- a NetworkPolicy that admits only the expected clients.

Read-only API replicas over the same SQLite online store have not been
tested, so they are not proposed here.
