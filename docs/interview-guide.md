# Interview and study guide

This guide maps common MLOps and data-engineering questions to the code and
tests in this repository. It also gives hands-on walkthroughs that you can
reproduce on a laptop. Every number comes from the synthetic demo or from the
committed benchmark run. None of it describes production experience.

## Questions

### 1. What is a point-in-time join, and why is joining on event time not enough?

**Answer.** For each training row (entity, prediction time `t`), a
point-in-time join uses only what was *known* at `t`. Events arrive late and
get corrected, so `event_time <= t` still admits facts that only became
available after `t`. FeatureOps also requires `available_at <= k`, where `k`
is the cutoff and defaults to `t`. It then takes the highest revision visible
at `k`.

**Code.** `contracts/features.py` (semantics) and `offline/historical.py`
(SQL).

**Tests.** `tests/oracle/test_point_in_time.py::test_hand_written_temporal_semantics`.
The figure [point_in_time.svg](assets/point_in_time.svg) draws that
fixture.

### 2. Name the clocks.

**Answer.**

- `event_time`: when it happened.
- `available_at`: when the platform could know it.
- `prediction_time t`: when the prediction is made.
- `cutoff_time k`: the knowledge cutoff, `k <= t`.
- `label_available_at`: when the label became known.
- `as_of`: when an online generation was computed.
- The availability watermark of a snapshot.

[temporal-semantics.md](temporal-semantics.md) defines each one.

### 3. How do you know the SQL is correct?

**Answer.** An independent pure-Python oracle (`offline/oracle.py`)
implements the same semantics without SQL. Randomized grid tests compare the
two on 80 cases: both modes, both window bounds, corrections that cross month
files, and multi-batch ingests. Three deliberately injected SQL bugs were
caught. Walkthrough B repeats one of them.

**Tests.** `test_sql_matches_oracle_on_random_grid_cases`,
`test_correction_into_a_pruned_month_file_is_still_visible`.

### 4. What is training/serving skew, and how is it prevented here?

**Answer.** Skew means the served value differs from the value the model was
trained on, usually because two implementations exist. Here, materialization
runs *the same* retrieval SQL with `t = k = as_of`. A parity check compares
the online values with offline retrieval, and it is also a release gate.

**Code.** `materialize/materializer.py`, `materialize/parity.py`.

**Tests.** `tests/integration/test_online_materialize.py::test_buggy_materialization_is_caught_by_parity`.

### 5. How do you detect leakage in a training set?

**Answer.** Each dataset build runs an audit with two parts:

- provenance counts: rows whose features used future or unavailable events;
- a recheck of sampled rows against the oracle.

Two deliberately leaky negative controls must fail it:

| control | rows using future events (demo) | test PR-AUC (invalid) |
|---|---|---|
| latest-values join | 7,968 | 0.201 |
| label-window join | 3,162 | 0.867 |

The valid model's test PR-AUC is 0.283. Leakage does not always *raise*
metrics: the latest-values control scored lower. So detection must come from
the audit, not from suspiciously good numbers.

**Code.** `training/audit.py`, `training/negative_controls.py`.

**Tests.** `test_negative_controls_fail_audit_and_cannot_train_by_default`.

### 6. Why split by time, with an embargo?

**Answer.** A random split puts later rows in training and earlier rows in
test, and overlapping label windows leak across the boundary. The split
here is by prediction time, with an embargo between splits. Set the
embargo to at least the label horizon plus the label delay. The default
is 48h, which is the demo's 24h horizon plus 24h delay. With that, every
training label was knowable before validation begins, and likewise for
validation and test. The audit checks the actual gaps against the
configured embargo; the demo gaps are 72h. The embargo is a
split-policy setting: nothing derives it from the label definition, so
a too-short embargo is a configuration mistake the audit will not catch.

**Code.** `training/dataset.py`.

**Tests.** `test_dataset_label_eligibility_splits_and_audit`.

### 7. How are delayed labels handled?

**Answer.** An observation enters training only if its label is non-null
and `label_available_at <= training_cutoff`. Labels are joined back after
retrieval by `observation_id`, so they never enter the feature query.

### 8. When is a feature change breaking?

**Answer.** It is breaking when a feature is removed, when a dtype changes,
or when the entity or source changes. Changed windows, filters or TTL are
semantic changes and need a new version. Only added features are additive.
The fingerprint covers semantics, not descriptions.

**Code.** `contracts/features.py::classify_changes`.

**Tests.** `test_fingerprint_tracks_semantics_not_descriptions`,
`test_registry_versions_compatibility_and_restart`.

### 9. How is a run reproducible?

**Answer.** Four things make it reproducible:

- immutable, content-addressed snapshots, datasets, runs and bundles;
- pinned snapshot ids in every manifest;
- floating-point aggregates computed in `event_id` order;
- thread caps.

The demo replays bitwise in a second process: same dataset bytes, model
checksum and predictions.

**Tests.** `tests/e2e/test_demo_replay.py`.

### 10. TTL, freshness and window: what is the difference?

**Answer.**

- **Window**: how far back a feature looks, for example 7 days.
- **Freshness**: the age of the online values, request time minus `as_of`.
- **TTL**: the maximum freshness that serving accepts. It is 36h in the
  demo, and beyond it serving rejects with `stale_feature`.

A 30-day window can be perfectly fresh.

**Tests.** `test_time_travel_and_staleness_are_rejected`.

### 11. How do you update an online store without partial reads?

**Answer.** Each refresh writes a full new generation, verifies it, and
publishes it with a pointer compare-and-set. A request reads every entity
from one generation inside one read transaction. Rollback moves the pointer
back.

**Tests.** `test_crash_during_materialization_keeps_previous_generation`,
`test_concurrent_reader_sees_one_generation_per_request`.

### 12. Backfill versus materialization?

**Answer.** A backfill computes historical values at many `as_of` points
into offline chunk files, for analysis or retraining. It never moves the
online pointer. Its mode is explicit: `as_known` gives what was known then,
`as_revised` uses today's corrections.

**Tests.** `test_backfill_matches_materialization_and_never_moves_online_pointer`,
`test_backfill_modes_are_explicit_and_distinct`.

### 13. What makes a pipeline idempotent and resumable?

**Answer.**

- Run ids are derived from the parameters, so resubmitting addresses the
  same run.
- Task keys form a Merkle chain over inputs and upstream keys.
- State is durable in the registry.
- Only transient errors are retried.
- A finished task is reused only if a verify hook confirms its output still
  exists and matches.

**Tests.** `test_crash_mid_run_leaves_truthful_state_and_resumes`,
`test_reuse_is_opt_in_via_verify_hooks`,
`test_killed_process_mid_task_is_resumable`.

### 14. How is a model released and rolled back?

**Answer.** Six gates run first: integrity, compatibility, leakage audit,
parity, metric versus baseline, and an inference smoke test. Promotion is
then a compare-and-set of the deployment pointer, with a reason in the audit
log. Rollback switches back to a retained compatible bundle. Serving
reloads on the next request.

**Tests.** `test_release_gates_refuse_leaky_and_unvalidated_bundles`,
`test_concurrent_predictions_during_release`.

### 15. Data drift versus concept drift: what can you monitor without labels?

**Answer.** Without labels you can monitor feature distributions (PSI for
numeric features, TVD or JS for categorical ones), null rates, freshness and
source health. Concept drift, a change in P(label | features), needs labels.
In the demo, injected drift raises alerts only on the shifted features
(`max_cart_value_7d` PSI 0.69, `last_channel` TVD 0.35), while a no-shift
control stays `ok`.

**Code.** `monitoring/profile.py`, `monitoring/monitor.py`.

**Tests.** `test_injected_drift_alerts_on_the_shifted_features_only`,
`test_no_shift_control_raises_no_drift_alerts`.

### 16. What happens if the process dies mid-write?

**Answer.** Every write follows the same pattern: stage, verify, then publish
by compare-and-set. A failure matrix raises an error at 10 failpoints
in-process and kills a subprocess at 7 of them. Each time it checks that
recovery converges to the identities of a clean run, with no leftovers.

**Docs and tests.** [reliability.md](reliability.md),
`tests/reliability/test_failure_matrix.py`.

### 17. Batch versus online inference here?

**Answer.**

- **Batch**: `featureops historical` and dataset builds, which do
  point-in-time retrieval for many observations.
- **Online**: `/v1/predict` reads one pinned generation.

In the committed medium benchmark profile, in-process prediction has a
median of 49.3 ms for one entity and 51.9 ms for 100 entities, so
per-request overhead dominates ([benchmarks.md](benchmarks.md)).

### 18. How would you observe this system?

**Answer.**

- Prometheus counters and histograms at `/metrics`.
- An append-only audit log.
- `featureops timeline`, which merges the audit log, online switches and
  pipeline tasks and labels inferred rows.
- `featureops lineage show`, a manifest graph
  ([lineage.svg](assets/lineage.svg)).
- `featureops verify`, which re-hashes every artifact.

### 19. What does CI actually verify?

**Answer.** `scripts/ci.py` runs lint, types, all test suites, the demo,
invariant gates over the demo output, a packaging test (the installed wheel
runs the demo) and security scans. The Jenkinsfile calls the same stages, but
it has never run on a Jenkins controller. Running the stages in a freshly
synced environment exposed a real undeclared dependency: `tzdata`, which
PyArrow needs for time zones on Windows.

### 20. What are the limitations?

**Answer.**

- One machine and one writer.
- SQLite stores.
- No Redis, MLflow or Airflow adapters yet.
- Model pickles are trusted local files.
- The split embargo is configured, not derived from the label definition.
- Synthetic data only.
- Verified on Windows only.
- Docker and Jenkins files are written but not run.

## Walkthroughs

Each walkthrough was run on the dev host with the commands shown. Run
`uv sync --frozen` first.

### A. Add a feature

This edits the tracked feature repo. Afterwards, delete the new file and
run `uv run featureops demo run --reset` to return to a clean demo
workspace.

1. Copy `feature_repo/feature_sets/customer_activity_v1.yaml` to
   `customer_activity_v2.yaml`.
2. Set `version: 2` and append a feature:

   ```yaml
     - name: store_purchase_count_30d
       transform: count
       window: 30d
       filters: [{field: event_type, op: eq, value: purchase}, {field: channel, op: eq, value: store}]
       dtype: int64
   ```

3. Validate, register and compare:

   ```bash
   uv run featureops registry validate
   uv run featureops registry register
   uv run featureops registry diff customer_activity@v1 customer_activity@v2
   ```

   Observed output: `customer_activity@v2 ... registered (additive)`. The
   diff lists one `added` change, with compatibility `additive`. Version 1
   is untouched, and the existing bundle keeps serving v1.
4. To use the new feature, materialize v2, train a bundle on a v2 dataset
   and promote it through the gates.

The new feature reuses an existing transform, so no new SQL or oracle code
is needed. A new *transform* would need both, plus oracle tests.

### B. Find a temporal leakage bug

1. Break the as-known availability filter in
   `src/featureops/offline/historical.py`: replace the `avail_cand = ...`
   line with `avail_cand = ""`.
2. Run the oracle tests:

   ```bash
   uv run pytest -q tests/oracle -x
   ```

   Observed: `test_hand_written_temporal_semantics` fails at once. With
   the filter gone, observation o1 counts event e3, which only became
   available after its cutoff.
3. Restore the file: `git checkout -- src/featureops/offline/historical.py`.

To see the same class of bug in a dataset, read the `negative_controls`
section of `.featureops/demo/results/demo/summary.json`. The audit fails
both leaky joins.

### C. Recover an interrupted materialization

This uses the CI workspace, so the demo workspace stays untouched.

1. Kill the demo during its first online write:

   ```bash
   FEATUREOPS_FAILPOINTS=materialize.mid_write:exit uv run featureops demo run --reset --config configs/ci.yaml
   ```

   Observed: exit code 70, the simulated kill. (In PowerShell, set
   `$env:FEATUREOPS_FAILPOINTS` first.)
2. Inspect, recover and verify:

   ```bash
   uv run featureops online generations customer_activity@v1 --config configs/ci.yaml
   uv run featureops materialize --feature-set customer_activity@v1 --config configs/ci.yaml
   uv run featureops verify --config configs/ci.yaml
   ```

What happened:

- After the kill, `online generations` shows one generation in `staging`
  with no rows published.
- Re-running `materialize` printed `published: gen_728943c76f3bf10c
  rows=997`. That is the same deterministic id that an uninterrupted demo
  publishes.
- `verify` reported `[OK]`.
- `featureops timeline` shows the `online.publish` and
  `materialize.publish` events.

### D. Diagnose drift without labels

After `uv run featureops demo run --reset`:

```bash
uv run featureops monitor run --reference ref_de333948fd724fac --now 2026-03-02T07:00:00Z
uv run featureops monitor run --reference ref_de333948fd724fac --generation gen_728943c76f3bf10c --now 2026-02-16T07:00:00Z
```

Observed:

- The first command reports status `alert`, with two alerts:
  `drift/tvd last_channel 0.3515` and `drift/psi max_cart_value_7d 0.6943`.
  It also prints the path of `report.html`.
- The second, the pre-drift control generation, reports `ok` with 0 alerts.

How to read the result:

1. Freshness and source checks are `ok`, so this is not a broken producer.
2. Null-rate deltas are small, so this is not a schema break.
3. Two related features moved, both driven by order amounts and channel mix.

The labels are not in yet, so this says the population changed, not that
the model got worse. The next step is a retrain decision, not an automatic
promotion.

### E. Roll back a model

On the demo workspace:

```bash
uv run featureops model list
uv run featureops model rollback --to bnd_20f23819f2409003 --reason "try B2"
uv run featureops model rollback --reason "back to the previous bundle"
uv run featureops model history
```

Observed:

- `model list` marks the active bundle with `*`.
- Each rollback prints the new deployment `seq` and the `previous_bundle_id`.
- After the second command, `bnd_aaff77c2621c9eae` is active again.
- Every switch is in `model history` and in the audit log.

A rollback refuses a bundle that is incompatible with the current
generation. To see the incompatible case from the serving side, read
`tests/integration/test_serving.py::test_rollback_without_history_and_unknown_bundle`
and runbook 3 in [runbooks.md](runbooks.md).
