# Pipelines and backfills

FeatureOps ships a small durable DAG runner (`featureops.pipelines.runner`).
It is local and single-writer by design; it is not a scheduler. Scheduling
(cron, Jenkins, an orchestrator) calls the CLI.

## Model

| concept | definition |
|---|---|
| parameters | resolved once when a run is created (e.g. source head snapshot, `as_of` = its watermark) and frozen into the run |
| run id | digest of (pipeline, version, parameters): the same parameters address the same run |
| task key | digest of (pipeline, version, task, logical inputs, upstream task keys): a Merkle chain |
| state | `pipeline_runs` / `task_runs` in the registry; each transition is its own committed transaction |

Behaviour, each covered by `tests/integration/test_pipelines.py`:

* **Duplicate submission**: a succeeded run is returned as `already_succeeded`
  and nothing executes, provided every task's `verify` hook still accepts its
  recorded output. If an output was lost or damaged since (for example a
  corrupted backfill chunk), the run is re-opened, audited as
  `pipeline.repair`, and exactly those tasks re-execute. Immutable artifacts
  (datasets, training runs) are never rewritten, so their repair fails
  closed (see `docs/reliability.md`).
* **Resume**: `pipeline resume <run_id>`, or submitting the same parameters
  again, re-executes only tasks that are not `succeeded`. Tasks left
  `running` by a killed process are re-executed; this is safe because every
  operation they call is content-addressed and idempotent.
* **Resume integrity**: a stored task row whose key differs from the key
  recomputed for the run (for example after a code change) is reset and
  re-executed rather than trusted.
* **Reuse is opt-in**: a task whose key already succeeded in *another* run
  is reused only if the task defines a `verify` hook and the hook accepts the
  recorded output (for example the dataset, run or bundle checksum still
  matches). Tasks without a hook always execute in a new run.
* **Retries**: only `TransientError` is retried, with bounded exponential
  backoff (`retries` per task, default 2). Any other error fails the task at
  once.
* **Dependency failure**: downstream tasks become `upstream_failed` and are
  not executed. Independent branches still run.
* **Locking**: the run holds the workspace writer lock. The lock is
  re-entrant per path and thread, so tasks can call ingest or materialize.
* **Changed source data**: a new head snapshot gives new parameters, so it
  gets a new run id and new task keys.

## Built-in pipelines

* `refresh`: `verify_snapshot -> materialize -> parity`. It materializes at
  the snapshot's availability watermark and fails the run if
  offline/online parity on a deterministic key sample fails.
* `train`: `build_dataset -> train -> bundle -> validate`. The release gates
  must pass. The run is identified by the observations file's SHA-256, not
  its path (`identity_exclude`), so a moved file addresses the same run. The
  training seed is part of the run identity but not of the `build_dataset`
  key, so a run with a new seed reuses the verified dataset.
* Killing the process mid-task (`pipeline.before.<task>:exit`) leaves the run
  resumable; `tests/integration/test_pipelines.py` does this in a
  subprocess and resumes it.

```
featureops pipeline run refresh --feature-set customer_activity@v1
featureops pipeline run train --feature-set customer_activity@v1 \
    --observations obs.parquet --cutoff 2026-02-16T00:00:00Z
featureops pipeline status <run_id>
featureops pipeline resume <run_id>
featureops pipeline list
```

## Backfills

`featureops backfill run` evaluates a feature set at a series of `as_of`
points (`--start`, `--end`, `--step`). It uses the same entity spine as
materialization and writes one Parquet file per chunk of points under
`backfills/<backfill_id>/`.

* `--mode as_known|as_revised` is explicit: as-known is what was knowable at
  each point; as-revised applies later corrections (analysis only).
* The snapshot is pinned, and `--end` may not exceed its availability
  watermark.
* Chunk files are written under a temporary name and renamed atomically. A
  chunk counts as done only if its recorded SHA-256 matches the file. A
  resume recomputes missing or corrupt chunks bit-identically, and
  `finalize` removes leftover temporary files.
* `--dry-run` prints the point and chunk counts, an upper bound on rows, a
  rough uncompressed size estimate and the free disk space. It writes
  nothing.
* Backfills never touch the online store or its current-generation pointer.
  This is tested via the switch log.
