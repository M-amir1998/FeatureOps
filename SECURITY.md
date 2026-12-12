# Security policy

FeatureOps is a development-stage portfolio project (`0.1.x`). It runs on one
machine, with synthetic data. It has not had an external security review.

## Reporting a vulnerability

Please report suspected vulnerabilities privately to the repository owner on
GitHub: use the repository's Security tab if private reporting is enabled,
otherwise contact the owner directly. Do not put exploit details in a public
issue. Expect an acknowledgement on a best-effort basis; there is no formal
response-time commitment.

## Deployment assumptions

- **One trusted operator per workspace.** The workspace directory, its SQLite
  databases and its model files are protected only by file-system
  permissions.
- **One writer process at a time.** All writes (ingest, register,
  materialize, promote) happen through the CLI or the library with file
  access. The HTTP API is read-only and has no write endpoints.
- **Loopback by default.** The API binds loopback by default. Binding any
  other address requires a token. Put a TLS-terminating reverse proxy in
  front of the API before exposing it to a network. FeatureOps itself does
  not speak TLS.
- **Token in the environment.** The API token comes from the environment
  variable named by `serving.auth_token_env`. It is never read from a config
  file and never written to logs or metrics.
- **Synthetic data only.** The repository contains no real personal data.
  Using real data would need its own privacy review.

## Threat model

| asset | threat | control | tested |
|---|---|---|---|
| workspace files | path traversal or symlink escape via manifest paths or names | path policy: relative paths only, no `..`, drive letters or NUL bytes; resolved paths must stay inside the workspace | `tests/security` |
| process | code execution via model pickles | models load only from the workspace artifact directory, after checksum and library-version checks; no model upload, no user-supplied pickles | `tests/security` (an unregistered pickle is never opened) |
| process | unsafe YAML (object tags, alias bombs, huge files) | `safe_load`, anchors and aliases refused, size caps on the feature repo and config files | `tests/security` |
| offline store | SQL injection via identifiers or filter values | identifiers come only from validated registry metadata and are quoted; every value is a bound parameter; filter literals must be declared categories | `tests/security` |
| API | unauthenticated access when exposed | non-loopback bind refused without a token; bearer token compared in constant time, as bytes | `tests/security` |
| API | oversized or slow requests | 64 KiB body cap that counts chunked bodies; at most 500 entities; strict schemas (extra fields rejected); one worker | `tests/security` |
| API responses | information disclosure | error bodies carry codes and messages, never workspace paths; `/metrics` holds counters and latencies, no entity data | `tests/security` |
| logs | leaking feature vectors or predictions | the service logs neither; uvicorn's access log records method, path, status and client address | code review |
| artifacts | silent corruption or tampering | SHA-256 recorded for snapshot files, datasets, models and backfill chunks; `featureops verify`; consumers re-check before use | `tests/reliability` |
| repository | committed secrets or private paths | pre-commit scan of staged files; the CI `scan` stage scans all tracked files | local CI |
| dependencies | known-vulnerable packages | locked versions with hashes (`uv.lock`); `pip-audit` in the CI `scan` stage | local CI |

The detailed controls and their tests are listed in
[docs/reliability.md](docs/reliability.md#security-controls).

## Known limitations

- **Pickle trust.** Anyone who can write to the workspace can replace a model
  file. The checksum stops accidental corruption, but not an attacker who can
  also edit `registry.db`.
- **One token for everything.** A single token protects all authenticated
  routes. There are no users, roles or per-route scopes, and no rate
  limiting.
- **No encryption at rest.**
- **Uvicorn's access log** includes client addresses. Configure log
  retention accordingly.
- **Containers are untested.** The Docker image and compose files have not
  been built or run.

## Scan results

The last local run was on 2026-12-12 (see [PROJECT_STATUS.md](PROJECT_STATUS.md)):

- `pip-audit` found no known vulnerabilities in the 32 locked runtime
  packages.
- The tracked-file secret and private-path scan was clean.
- All runtime dependency licences are permissive.
- Gitleaks was not available and did not run.

A clean scan does not mean the software is secure.
