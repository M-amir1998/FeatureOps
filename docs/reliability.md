# Reliability

Status: **tested locally** (Windows 11 dev host, synthetic data). Nothing
here has run in a service profile or a deployment.

This page lists the failures FeatureOps is tested against, what state each
one leaves, how to recover, and what is *not* covered. Each claim names the
test that backs it.

## Failure-injection matrix

Failpoints are armed only through the `FEATUREOPS_FAILPOINTS` environment
variable (`name:raise` or `name:exit`); no API or CLI enables them.

* `raise` throws `SimulatedCrash`, which unwinds `with`/`finally` blocks
  (lock release, SQLite rollback). It tests **exception safety**.
* `exit` calls `os._exit(70)` in a child process, with no unwinding. It tests
  **process death**.

Each case checks four things:

1. the failpoint fired;
2. the state left behind is the safe one;
3. after recovery (re-running the same command one simulated hour later,
   then `snapshots reconcile --apply`), every identity equals a clean run's;
4. nothing is left over: no staging dirs, orphan segments, staging
   generations or temporary chunk files.

"Every identity" means:

* snapshot ids and file row content;
* that every file still matches its recorded SHA-256;
* generation ids, row counts and checksums;
* the switch log;
* registry objects;
* pipeline run ids, task keys and task outputs;
* backfill chunk hashes.

| failpoint | interrupted between | safe state asserted | recovery | raise | exit |
|---|---|---|---|---|---|
| `snapshot.after_staging` | segment files written to staging, not yet moved | head unchanged | re-run ingest; `snapshots reconcile --apply` removes the stale staging dir | ✓ | ✓ |
| `snapshot.before_commit` | segment moved into place, registry not committed | head unchanged | re-run ingest (the unreferenced segment is replaced) | ✓ | ✓ ¹ |
| `snapshot.after_commit` | registry committed, before return | head advanced | re-run is a no-op returning the same snapshot id | ✓ | ✓ |
| `materialize.mid_write` | some write batches of a staging generation | previous generation still serves | re-run resets and rewrites the staging generation | ✓ | ✓ |
| `materialize.before_publish` | staging generation complete and verified | previous generation still serves | re-run | ✓ | ✓ |
| `materialize.after_publish` | online pointer switched, registry not updated | new generation serves; registry status `staged` | re-run (`already_published`, registry repaired) **or** `online reconcile`; both audit `materialize.publish_recovered` | ✓ | ✓ |
| `pipeline.after.materialize` | task recorded `succeeded`, next task not started | materialize `succeeded`, parity `pending`, run interrupted | resubmit; the finished task is not re-run | ✓ | ✓ |
| `pipeline.before.parity` | task marked `running` | parity `running`, run interrupted | resubmit/resume re-runs parity | ✓ | ✓ ² |
| `backfill.chunk_written` | chunk written to a temporary file, not renamed | temp file present, no backfill object | resubmit; `finalize` deletes stale temp files | ✓ | ✓ |
| `pipeline.before.chunk_0001` | first chunk done, second started | `chunk_0000` succeeded | resubmit; the verified chunk is skipped | ✓ | – |

¹ `tests/integration/test_ingest.py` · ² `tests/integration/test_pipelines.py` ·
all other cells: `tests/reliability/test_failure_matrix.py`.

`ingested_at` (operational metadata, not identity) is stored in segment rows.
So a retry that happens later writes byte-different files with the same rows,
the same content hashes and the same snapshot id. Every downstream identity
(generations, datasets, backfill chunks) is unaffected; the matrix compares
file row content plus each file's own recorded hash.

### Not covered

* **Power loss.** `os._exit` keeps the OS page cache, so these tests do not
  show durability across power failure. FeatureOps relies on SQLite's
  journal and atomic renames, and does not `fsync` directories.
* **Running out of space mid-write (ENOSPC).** The free-space guard below
  checks before a write; a disk that fills during the write is not tested.
* **Multiple hosts.** The writer lock is a local file lock. Writers on two
  machines sharing a network drive are unsupported.
* **Repairing SQLite corruption.** It is detected (`featureops verify`), not
  repaired.

## Corrupted artifacts

Tests flip one byte in place (same length), so detection is by hash, not size
(`tests/reliability/test_corruption.py`). `featureops verify` scans
everything; consumers also check what they use.

| artifact | `featureops verify` | checked when consumed | outcome |
|---|---|---|---|
| snapshot file | SHA-256 + row count | `snapshots verify`; refresh pipeline `verify_snapshot` | refresh run fails at `verify_snapshot`, `materialize` is `upstream_failed`, the current generation keeps serving |
| dataset | SHA-256 | `load_dataset` (every training use) | `IntegrityError`. Datasets are immutable and never rewritten, so resubmitting the train run fails closed |
| training-run model | SHA-256 | `create_bundle` | `IntegrityError`, no bundle |
| bundle model | SHA-256 | `load_bundle_model`, release gate `artifact_integrity` | refused **before** deserialization (the test patches `joblib.load` to fail if called) |
| backfill chunk | SHA-256 | backfill resubmission | the run is re-opened (`pipeline.repair`), only the damaged chunk re-executes, and it comes back bit-identical |
| online generation rows | re-checksum vs generation record and registry | publish-time verification; offline/online parity | reported; per-request reads do not re-checksum |
| registry / online store | SQLite `quick_check` | – | unreadable registry: `verify` exits 8 and names it |

Plain `materialize`, `historical build` and dataset builds do **not** re-hash
snapshot files on every run, for cost reasons. Use the refresh pipeline or
`featureops verify` when integrity matters.

**Known limitation:** immutable artifacts (snapshot files, datasets, runs,
bundles) have no in-place repair; restore them from a backup of the
workspace.

A resubmitted run that already succeeded is re-checked first: if any task's
`verify` hook rejects its recorded output, the run reopens and exactly those
tasks re-execute.

## Disk guards

* `featureops doctor` reports `warn` (not `fail`) when free space on the
  workspace volume is below `limits.min_free_disk_gib` (default 20 GiB).
* Snapshot segment, dataset and backfill chunk writes call
  `ensure_free_space`. If free space is below the data's in-memory size plus
  512 MiB of headroom, the write is refused with `insufficient_disk` (exit
  code 13) before any file is created. The same command succeeds once space
  is freed (`tests/reliability/test_disk_guard.py`).
* `backfill run --dry-run` prints an upper-bound size estimate and the free
  space, and writes nothing.
* Not guarded: SQLite growth of the registry and online store, and model
  files (small).

## Security controls

Tested in `tests/security/test_security.py` unless noted.

| control | behaviour |
|---|---|
| workspace path policy | manifest paths with `..`, `\`, drive letters, UNC prefixes, a leading `/`, NUL or empty segments are refused; paths must resolve inside the workspace |
| model loading | only from the workspace artifact directory, after SHA-256 and scikit-learn version checks; a crafted pickle in place of a model is never executed |
| YAML | 256 KiB limit, `safe_load` only, anchors/aliases refused, errors name the file and line but never the absolute path |
| identifiers | feature, entity and field names must match `^[a-z][a-z0-9_]{0,62}$` |
| filter literals | must be declared categories of the field, and are bound SQL parameters, never interpolated (an injection-shaped literal matches no rows) |
| API body size | 64 KiB, enforced on received bytes, so a chunked body without `Content-Length` is capped as well |
| API auth | optional bearer token, compared in constant time as bytes; malformed or non-ASCII headers get 401, not 500 |
| API surface | fixed route inventory: no SQL, uploads or historical retrieval; strict request schemas (unknown fields, more than 500 entities or more than 4 key parts are 422); error bodies carry no paths or tracebacks |
| serve bind | loopback by default; refuses `0.0.0.0`, `::` or a LAN address unless a token is configured; one worker |
| repository hygiene | `scripts/precommit_check.py` blocks private paths, account names, keys and tokens in staged files |

Out of scope for v0.1: TLS (terminate at a reverse proxy), rate limiting,
multi-user authorization, secret stores beyond one environment variable.

## Incident timeline

`featureops timeline` merges three recorded sources into one ordered view:

* the registry audit log;
* the online store's switch log;
* the last recorded state of every pipeline task.

```
featureops timeline --since 2026-03-01T00:00:00Z --subject gen_8de6
featureops timeline --json --output incident.md
```

A killed process records nothing as it dies, so crashes are **inferred**
from what they leave behind, and such rows are labelled:

* a task with more than one attempt;
* a task left `running` while no process holds the writer lock;
* a publish recovered after an interruption;
* an online switch with no matching registry event.

The task table keeps only the last start/finish time and an attempt count,
so the timeline does not reconstruct individual attempts. Events with the
same timestamp are ordered registry → online → pipeline, so their relative
order is not causal. When more events match than `--limit`, the newest are
kept and the output says so. Absolute workspace paths are redacted.

Excerpt from the synthetic crash-and-recover scenario in
`tests/reliability/test_timeline.py`: a crash after an online publish, a
crash before parity, recovery, then a rollback. Simulated clock; ingest rows
and long hashes removed.

| time (UTC) | source | event | subject | inferred |
|---|---|---|---|---|
| 2026-01-12T00:35:00Z | online | online.publish | gen_c730478aa3d35986 | |
| 2026-01-12T01:35:00Z | registry | materialize.publish_recovered | gen_c730478aa3d35986 | publish completed before an interruption; registry repaired via retry |
| 2026-01-13T00:35:00Z | registry | pipeline.start | prun_a94c1472fefd1dab | |
| 2026-01-13T00:35:00Z | online | online.publish | gen_b208a8b3ad88a518 | |
| 2026-01-13T01:35:00Z | registry | pipeline.start | prun_a94c1472fefd1dab | |
| 2026-01-13T01:35:00Z | registry | pipeline.finish | prun_a94c1472fefd1dab | |
| 2026-01-13T01:35:00Z | online | online.rollback | gen_c730478aa3d35986 | |
| 2026-01-13T01:35:00Z | pipeline | task.succeeded | prun_a94c1472fefd1dab/parity | attempts=2: retried or resumed after a failure or interruption |

## Operator commands

| situation | command |
|---|---|
| check everything | `featureops verify` (exit 8 on any problem) |
| reconstruct what happened | `featureops timeline` |
| stale staging dirs / orphan segments | `featureops snapshots reconcile` (dry run), then `--apply` |
| registry behind the online store | `featureops online reconcile <feature_set>` |
| unfinished pipeline run | `featureops pipeline resume <run_id>` (or resubmit the same command) |
| abandoned staging generations | `featureops online prune <feature_set> --apply` |
