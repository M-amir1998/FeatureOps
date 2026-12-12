# Temporal semantics and leakage prevention

This is the normative definition of what a feature value means in FeatureOps.
The DuckDB SQL compiler (`src/featureops/offline/historical.py`) and the
independent Python oracle (`src/featureops/offline/oracle.py`) both implement
this document; the test suite compares them on randomized fixtures.

## Clocks

| Time | Column | Meaning |
|---|---|---|
| event time | `event_time` | when the event happened in the modeled world |
| availability time | `available_at` | when the event first became usable by the modeled system |
| ingestion time | `ingested_at` | when this pipeline persisted it (operational only, excluded from content identity) |
| prediction time `t` | `prediction_time` | when a prediction is (or would have been) made |
| knowledge cutoff `k` | `cutoff_time` | latest availability admitted for that prediction; defaults to `t`, must be `<= t` |
| label availability | `label_available_at` | when the label became known (training eligibility) |
| materialization as-of | generation `as_of` | the `t = k` at which an online generation was computed |

All timestamps are timezone-aware UTC with microsecond precision. Naive
timestamps are rejected; other offsets are converted to UTC.

## Visibility, windows and filters

For an observation `(entity, t, k)`:

1. **Visibility (as-known, default).** An event revision is visible iff
   `available_at <= k` and no *higher* revision of the same `event_id` has
   `available_at <= k`. The visible revision is chosen *before* any window is
   applied, so a correction that moves an event's time out of a window removes
   the event instead of resurrecting the older revision.
2. **Window.** A visible event is in a feature's window iff
   `t - window < event_time <= t` (lower bound exclusive, upper bound inclusive).
   With `window_upper: exclusive` the upper bound is `event_time < t`
   (strictly prior events only).
3. **Filters.** An AND of simple predicates over payload fields. Comparisons
   with NULL are never true (SQL three-valued logic); use `is_null` /
   `not_null` explicitly.

`as_revised` mode ignores availability and uses the highest revision in the
snapshot (revised historical truth). It is for analysis and backfill
comparisons only; the leakage audit flags it for training.

## Transforms

| transform | value over selected events | empty window |
|---|---|---|
| `count` | number of events | 0 |
| `distinct_count` | distinct non-null `field` values | 0 |
| `sum` | sum of non-null `field` values | 0 |
| `mean`, `min`, `max` | over non-null `field` values | NULL |
| `latest` | `field` of the latest event whose `field` is non-null; order `event_time` desc, then `event_id` desc | NULL |
| `recency` | `(t - max(event_time)) / unit` | NULL |
| `ratio` | `inputs[0] / inputs[1]` using the inputs' final values; zero denominator -> NULL or 0 | NULL if an input is NULL |

`missing: {policy: default, value: X}` replaces a NULL result with `X`.
Defaults are part of the immutable definition, never learned from data.

### Missing values, end to end

Take a customer with views but no purchase in the last 30 days, at time `t`:

| feature | policy | value | why |
|---|---|---|---|
| `purchase_count_30d` | none needed | 0 | `count` of an empty window is 0 |
| `avg_order_value_30d` | `missing: {policy: "null"}` | NULL | `mean` of nothing is undefined, and the null is kept |
| `last_channel` | `missing: {policy: default, value: unknown}` | `unknown` | no event in the window, so the default from the definition applies |
| `hours_since_last_purchase` | none | NULL | `recency` with no matching event |

The model pipeline handles the NULLs the same way in training and serving:

- Numeric features are imputed with the training-split median, and a
  missing-indicator column is added.
- Categoricals are one-hot encoded and ignore unseen categories.

Both are fitted on the training split only and frozen in the bundle.

An entity with no history at all (`c_never_seen` in the demo) has no row in
the online generation. With the bundle's default
`missing_entity_policy: empty_history`, serving uses the empty-window values
that materialization computed with the same SQL and stored in the generation
manifest. The response marks the prediction (`*` in the demo log). With
`missing_entity_policy: reject`, the request fails with `missing_entity`
instead.

Floating-point `sum` and `mean` are evaluated over values collected in
`event_id` order (`list_sum`/`list_avg`), so DuckDB results are bitwise
reproducible regardless of thread scheduling; a plain parallel `sum` is not
associative in the last bits, and such differences were observed to change
downstream model selection. Comparisons between DuckDB and the Python oracle
use an explicit tolerance (relative 1e-9); no bitwise equality across engines
is claimed.

Revision visibility is computed over every file of the pinned snapshot.
Only candidate events (the window) are read from files pruned by event time,
so a correction that moves an event into another month's file still
supersedes the older revision.

## Tie-breaking

Event rows never depend on incidental storage order. Latest-value ties on
`event_time` are broken by `event_id` (descending); revision selection uses
the revision number. Observation output order equals input order, and
duplicate `(entity, t)` observations with different `observation_id`s are
kept.

## What is guaranteed - and what is not

Guaranteed (and tested) under the supported single-writer model:

* No event with `event_time > t` (or `>= t` in exclusive mode) contributes.
* No event revision with `available_at > k` contributes in `as_known` mode.
* Appending events that are in the future of, or unavailable at, every
  observation's cutoff does not change any historical value.
* A pinned snapshot reproduces identical values after later ingestion.
* Row order of events or observations does not change results.

Not guaranteed: correctness of the source's own `available_at` values. The
system can only enforce recorded availability. If a source back-dates
availability, or a replay invents availability, leakage can still occur. The
synthetic generator models availability explicitly (nightly store uploads,
late arrivals, delayed corrections); a real source must document how
`available_at` is produced.

## Availability watermark

Every snapshot records an `availability_watermark` W: the claim that all
events with `available_at <= W` are contained in the snapshot. A batch
declares it (the demo declares the end of the day it covers), otherwise it is
inferred as the batch's maximum `available_at`. W is monotonic; rows that
arrive with `available_at <= W(parent)` are counted as `late_rows` (a
watermark violation, surfaced by monitoring).

* Materialization defaults `as_of` to W and refuses `as_of > W`
  (`as_of_beyond_watermark`). Without this bound a generation computed at
  06:00 from a snapshot complete only to 00:00 would disagree with offline
  retrieval at the same `as_of` once the missing batch lands.
* Training dataset builds refuse observation cutoffs beyond W
  (`cutoff_beyond_watermark`).
* Invariant (tested): values of a generation at `as_of <= W` equal offline
  retrieval at `as_of` under every later snapshot when `late_rows == 0`.
* Limitation: W is snapshot metadata, so a batch without new rows does not
  advance it.

## TTL vs freshness vs window

* **Window** decides which events a feature aggregates (historical semantics).
* **Freshness/TTL** (`ttl` on the feature set) bounds how old a *materialized
  online generation* may be relative to a request time before it is stale.
* **Retention** decides how long old generations are kept for rollback.

These are three separate mechanisms with separate tests.

## Example: the leak this prevents

A customer's in-store purchase at 17:30 is uploaded in the nightly batch and
becomes available at 02:00 the next day. For a prediction at 18:00, a naive
"join on event_time <= t" counts that purchase although the system could not
have known about it until 02:00. In FeatureOps the purchase is invisible at
`k = 18:00` and becomes visible for predictions with `k >= 02:00`.
