# Runbooks

Each runbook gives the symptom, how to confirm it, what to do, and how to
check that it worked. Commands assume the workspace from your config. Pass
`--config` or set `FEATUREOPS_CONFIG` for another one. The commands in these
runbooks do not delete data; only `--apply` options delete, and the runbooks
say when.

Start most investigations with these two commands:

```bash
uv run featureops timeline --since <ISO time>    # what happened, in order; inferred rows are labelled
uv run featureops verify                         # re-hash every registered artifact; exit 8 on problems
```

## 1. A materialization was interrupted

**Symptom.** `materialize` or a `refresh` pipeline died. Serving still
returns the previous generation.

**Confirm.**

```bash
uv run featureops online generations customer_activity@v1   # staging generation, switch log
```

**Act.** Run exactly the same command again. The generation id is
deterministic, so the retry resets the staging rows and rewrites them:

```bash
uv run featureops materialize --feature-set customer_activity@v1 [--as-of ...]
```

If the process died *after* the online pointer switched, the registry still
shows the generation as `staged` while it serves. The retry reports
`already_published` and repairs the registry status. To repair it without
re-running:

```bash
uv run featureops online reconcile customer_activity@v1
```

**Verify.** `online generations` shows the new generation as current.
`timeline` shows `materialize.publish_recovered`. `verify` exits 0.

## 2. Predictions fail with `stale_feature`

**Symptom.** The API returns 409 `stale_feature`.

**Confirm.** The current generation's `as_of` is older than the feature
set's `ttl` (36h in the demo) at the request time. `/v1/predict` errors and
`online generations` both show `as_of`.

**Act.** Ingest the missing source batches, then materialize at the new
watermark (runbook 1). `as_of` cannot pass the snapshot's availability
watermark, so a stuck producer shows up as a stuck watermark:

```bash
uv run featureops monitor run --reference <reference_id>   # source_watermark_lag_hours, generation_age_hours
```

Do not relax the TTL to make the error go away. A bundle with
`stale_policy: flag` serves stale features with a flag instead of
rejecting them. That choice is made when the bundle is created.

## 3. Predictions fail with `incompatible`

**Symptom.** The API returns 409 `incompatible` after a new feature set
version or a new bundle.

**Confirm.** The active bundle's fingerprint, feature order or dtypes do not
match the current generation:

```bash
uv run featureops model show <bundle_id>
uv run featureops online generations <feature_set_version>
```

**Act.** Roll back whichever side changed:

```bash
uv run featureops model rollback --reason "incompatible with current generation"
uv run featureops online rollback customer_activity@v1 --to <generation_id> --reason "..."
```

The longer-term fix is to train a bundle against the new feature set version
and promote it through the gates.

## 4. Roll back a model

```bash
uv run featureops model history
uv run featureops model rollback [--to <bundle_id>] --reason "..." [--actor <name>]
```

**What happens.** Rollback moves the deployment pointer back to the previous
retained, compatible bundle, using compare-and-set. It is recorded in the
audit log. Serving picks up the change on its next request.

**Verify.**

- `curl -s localhost:8765/v1/model` shows the expected `bundle_id` and
  `deployment_seq`.
- The `bundle_id` in a prediction response matches.

## 5. A drift alert fired

**Symptom.** A `monitor` task output or a report has status `alert`.

**Read the report.** Open `results/monitoring/<report_id>/report.html`.
Drift scores compare the current generation with the frozen reference;
[monitoring.md](monitoring.md) explains how to read them.

**Separate data problems from population change.**

1. Freshness and source checks first. A late or broken producer can look
   like drift.
2. `null_rate_delta` and `quarantine_ratio`. These point to schema or
   upstream breakage.
3. Which features moved, and whether they share an input. In the demo, the
   injected change shows up in `max_cart_value_7d` (amounts) and
   `last_channel` (channel mix).

**Decide.** Drift in features is not evidence that model quality dropped:
labels arrive later. Nothing retrains or promotes automatically. If labels
confirm a problem, train a new bundle (`pipeline run train`), validate it
and promote it ([ADR 0008](adr/0008-manual-release-gate.md)).

## 6. A pipeline or backfill stopped halfway

```bash
uv run featureops pipeline list
uv run featureops pipeline status <run_id>
uv run featureops pipeline resume <run_id>     # or resubmit the identical command
```

**What a rerun does.**

- Succeeded tasks are reused only if their outputs still verify.
- Damaged outputs are re-executed, and the audit log records
  `pipeline.repair`.
- A backfill rerun skips chunks already written and verified.
- Only transient errors are retried automatically.

## 7. An ingest was interrupted

A crash before the commit leaves unreferenced staging files. Readers never
see them.

```bash
uv run featureops snapshots reconcile           # dry run: lists orphans
uv run featureops snapshots reconcile --apply   # deletes only unreferenced staging dirs and segments
```

Then re-run the ingest. An identical batch is a no-op. The same event
revision with different content is refused as a conflict.

## 8. The disk is filling up

**Symptom.**

- `doctor` warns below `limits.min_free_disk_gib` (20 GiB).
- Writes fail with `insufficient_disk` (exit 13) when free space would drop
  below the write's size plus 512 MiB of headroom.

**What uses space.** The workspace holds:

- source segments;
- datasets;
- model artifacts;
- online generations;
- backfill chunks.

`tmp/` holds DuckDB spill.

**Act.**

```bash
uv run featureops online prune customer_activity@v1            # dry run
uv run featureops online prune customer_activity@v1 --apply    # keeps current, previous and deployment-pinned generations
uv run featureops backfill run ... --dry-run                   # size estimate before a large backfill
```

Snapshots, datasets and bundles are immutable and have no retention
command. Never delete files under the workspace by hand: manifests reference
them, and `verify` will report them as missing.

## 9. An artifact is corrupted

**Symptom.** A consumer raises `integrity_error`, or `featureops verify`
exits 8.

**Act.**

- **Derived artifacts.** Datasets, backfill chunks and online generations
  are rebuilt by re-running the producing command or pipeline. A resubmitted
  pipeline run repairs its own damaged outputs.
- **Model bundles.** A corrupted bundle is never loaded, so roll back to a
  retained bundle (runbook 4).
- **Source snapshot files.** These are the only inputs that cannot be
  derived. Restore them from a backup of the workspace.

Datasets and training runs are immutable. A corrupted existing artifact is
reported, never silently rewritten.

## 10. `lock_timeout`

Another writer holds `writer.lock`. That can be an ingest, a
materialization, a promotion or a pipeline. Wait for it to finish. If the
process died, the OS has already released the lock. Never delete
`writer.lock` while a writer may be running.
