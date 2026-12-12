# API and CLI reference

## HTTP API

`featureops serve` runs one FastAPI worker. By default it binds 127.0.0.1:8765
(`serving.host` and `serving.port` in the config). It refuses any
non-loopback address unless an API token is configured.

| method and path | auth | purpose |
|---|---|---|
| `GET /healthz` | none | the process is up: `{"status": "ok"}` |
| `GET /readyz` | none | the deployed bundle and current generation load: 200 `{"ready": true, ...}` or 503 with the reason |
| `GET /v1/feature-sets` | none | registered feature set versions with fingerprints and features |
| `GET /v1/model` | token | the active bundle: id, model, feature set, fingerprint, features |
| `POST /v1/features:retrieve` | token | feature values for up to 500 entities from one pinned generation |
| `POST /v1/predict` | token | predictions for up to 500 entities |
| `GET /metrics` | token | Prometheus text format |

**Authentication.** When `serving.auth_token_env` names an environment
variable and that variable is set, the routes marked *token* need
`Authorization: Bearer <token>`. The token is compared in constant time, as
bytes. With no token configured, the server only binds loopback and the
routes are open to local callers.

**Limits.**

- Request bodies are capped at 64 KiB, including chunked uploads (413).
- Unknown fields are rejected.
- Entity keys have 1-4 parts.
- `limits.max_request_entities` (default 500) caps the entities per request.

### Predict

```bash
curl -s -X POST http://127.0.0.1:8765/v1/predict \
     -H "content-type: application/json" \
     -d '{"entities": [{"key": ["c00001"]}]}'
```

The response below is real, recorded from the demo workspace with
`--clock-at 2026-03-02T07:00:00Z`:

```json
{"bundle_id": "bnd_aaff77c2621c9eae", "model_name": "logreg_a10",
 "feature_set_version": "customer_activity@v1",
 "generation_id": "gen_8de66575e04e549a",
 "generation_as_of": "2026-03-02T00:00:00.000000Z",
 "feature_age_seconds": 25200.0, "deployment_seq": 3,
 "predictions": [{"entity_key": "s6:c00001", "probability": 0.1395184680465134,
                  "predicted_class": 0, "reason_codes": []}]}
```

`request_time` (ISO-8601 with an offset) is optional. It defaults to the
server clock. Every response names the bundle and the generation that
produced it.

### Retrieve features

```bash
curl -s -X POST "http://127.0.0.1:8765/v1/features:retrieve" \
     -H "content-type: application/json" \
     -d '{"feature_set_version": "customer_activity@v1", "entities": [{"key": ["c00001"]}]}'
```

The response lists one record per entity, with `status` set to `ok` or
`missing_entity` and the feature values. Optional `generation_id` pins an
older retained generation.

### Errors

Errors are JSON objects of the form `{"error": <code>, "message": ...,
"details": {...}}`. They never contain workspace paths.

| code | HTTP | meaning |
|---|---|---|
| `invalid_input`, `schema_error`, `path_policy_violation` | 422 | bad request, for example a request time before the generation's `as_of` (no online time travel) |
| `not_found`, `missing_entity` | 404 | unknown feature set or generation, or an entity absent when the policy is `reject` |
| `stale_feature`, `incompatible`, `conflict` | 409 | the generation is older than the feature set TTL, or the bundle and generation disagree on fingerprint, features or dtypes |
| `store_unavailable` | 503 | a store cannot be opened |
| `unauthorized` | 401 | missing or wrong token |
| other FeatureOps errors, e.g. `integrity_error` | 500 | the body carries the code and message; an unexpected exception returns a generic 500 |

## CLI

```
featureops --help
featureops <group> <command> --help
```

| group | commands |
|---|---|
| `doctor`, `version` | environment checks (read-only), version |
| `snapshots` | `ingest`, `list`, `verify`, `reconcile [--apply]` |
| `registry` | `validate`, `register`, `list`, `describe`, `diff` |
| `historical` | point-in-time retrieval for an observations file |
| `train` | build a dataset, train candidates, package a bundle |
| `model` | `list`, `show`, `validate` (gates), `promote`, `rollback`, `history` |
| `materialize` | compute and publish a generation (`--as-of`, default: the watermark) |
| `online` | `get`, `generations`, `rollback`, `prune [--apply]`, `reconcile` |
| `predict`, `serve` | predictions without HTTP; the API server |
| `pipeline` | `run refresh\|train`, `status`, `resume`, `list` |
| `backfill` | `run [--dry-run]` |
| `monitor` | `reference --dataset`, `run --reference` |
| `lineage` | `show <id> [--mermaid]` |
| `verify`, `timeline` | integrity scan; incident timeline |
| `demo` | `run [--reset]` |
| `bench` | `run --profile ...` |

**Common options.**

- `--config/-c` selects the config. The default is `configs/demo.yaml`, or
  the file named by `FEATUREOPS_CONFIG`.
- `--json` emits machine-readable output.
- `--clock-at` sets a simulated "now", for the synthetic demo timeline.

**Exit codes.**

| code | meaning |
|---|---|
| 0 | success |
| 1 | other error |
| 2 | invalid input |
| 3 | not found |
| 4 | conflict |
| 5 | incompatible |
| 6 | missing entity or stale feature |
| 7 | store unavailable |
| 8 | integrity error, or `verify` found problems |
| 9 | gate failed |
| 10 | lock timeout |
| 11 | transient |
| 13 | insufficient disk |
