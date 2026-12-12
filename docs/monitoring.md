# Monitoring

`featureops monitor` checks a *current window* against a *frozen reference*.
The current window is an online generation (the current one by default) or a
backfill. Every run writes `report.json`, `report.md` and a static
`report.html` (no scripts or external assets) under
`results/monitoring/<report_id>/`, and registers a `monitor_report` object.
All data is synthetic.

```
featureops monitor reference --dataset <dataset_id> --split test
featureops monitor run --reference <reference_id> [--generation <id> | --backfill <id>] \
    [--now 2026-03-02T07:00:00Z] [--fail-on never|warn|alert]
```

The `refresh` pipeline adds a `monitor` task when it is created with a
`reference_id`. Alerts are reported in the task output; they do not fail the
run.

## Checks

| category | check | default threshold | notes |
|---|---|---|---|
| freshness | `generation_age_hours` | warn >= 27h, alert >= 36h | `now - as_of` of the generation |
| freshness | `source_watermark_lag_hours` | alert > 30h | `now -` watermark of the latest snapshot ingested by `now`; daily batches mean a 24h period plus grace |
| freshness | `watermark_violations` | warn > 0 | rows that arrived at or before the previous watermark (last 7 snapshots) |
| source | `late_arrival_ratio` | alert > 0.3 | `available_at - event_time > 2h`, last 7 days of the window's snapshot |
| source | `correction_ratio` | informational | revision > 0 |
| source | `quarantine_ratio` | alert > 0.02 | rejected / received over the last 7 days of ingests |
| quality | `row_count`, `non_finite`, `all_null`, `constant` | see report | |
| drift | `psi` (numeric) | warn >= 0.1, alert >= 0.25 | frozen inverted-CDF quantile bins, proportions floored at 1e-4 |
| drift | `tvd` (categorical) | warn >= 0.075, alert >= 0.15 | top-20 categories + `__other__`; JS divergence reported too |
| drift | `null_rate_delta` | warn >= 0.05, alert >= 0.1 | absolute difference of null rates |

A drift check with fewer than `min_sample_size` (200) non-null values is
reported as `insufficient_data`, never as `ok`. Thresholds live in the
`monitoring` section of the config.

## Reading the scores

All scores compare the current window with the frozen reference. The
current window is binned with the reference's own edges and categories.

**PSI (population stability index), numeric features.** The reference's
non-null values are split into up to 10 quantile bins. Let `e_i` and `a_i`
be the shares of reference and current values in bin `i`. Shares are
floored at 1e-4 so an empty bin stays finite. Then:

```
PSI = sum_i (a_i - e_i) * ln(a_i / e_i)
```

PSI is 0 for identical distributions and grows as probability mass moves
between bins. A worked example with two bins: the reference has 50/50, the
current window 60/40.

```
PSI = (0.6 - 0.5) ln(0.6/0.5) + (0.4 - 0.5) ln(0.4/0.5)
    = 0.0182 + 0.0223
    = 0.041                          (below warn 0.1)
```

The same window at 80/20 gives PSI = 0.42, above alert 0.25. PSI ignores
order inside a bin and depends on the binning, so treat it as a ranking
signal, not a test statistic.

**TVD (total variation distance), categorical features.**

```
TVD = 1/2 * sum_k |p_k - q_k|
```

This is the share of probability mass that would have to move to turn one
distribution into the other. In the demo, `last_channel` went from roughly
the reference channel mix to one shifted toward `app`, and TVD = 0.35: about
35% of the mass changed category. The report also gives the Jensen-Shannon
divergence in base 2, which is bounded between 0 and 1.

**Null-rate delta.** This is `|null_rate(current) - null_rate(reference)|`.
A jump usually means upstream breakage, such as a dropped field or a filter
that stopped matching, rather than a change in the population.

**What a drift alert does not mean.** These checks look at features only.
Labels arrive later, so an alert cannot say whether the relationship between
features and outcome changed (concept drift), or whether model quality
dropped. That is why alerts never retrain or promote anything
([ADR 0008](adr/0008-manual-release-gate.md)).

## Reference warm-up guard

A window cannot look back before the data starts. Training rows observed
within the first *max feature window* (30 days here) of source history
therefore have truncated windowed features. Against a warmed-up serving
window, they read as drift. `build_reference` records the truncated fraction
and turns it into a warning. In the demo, 100% of the train-split rows are
truncated. With a train-split reference, monitoring flagged
`purchase_count_30d`, `spend_sum_30d`, `distinct_channels_30d` and both
recency features (PSI 0.27-0.36, all alerts) before any drift existed. The demo uses the
test split (0% truncated) as its reference.

## Demo results (synthetic, default scenario, measured on the dev host)

| window | as of | status | alerts |
|---|---|---|---|
| G1, no-shift control | day 42 | ok | none |
| G3, drift from day 49 (amount x1.6, channel mix toward app, more missing channels) | day 56 | alert | `last_channel` TVD 0.35, `max_cart_value_7d` PSI 0.69 |

Features with 30-day windows move only partially within one drifted week,
for example `avg_order_value_30d` PSI 0.07 (below warn). Count features are
unaffected by this drift and stay below 0.02. Exact values are in the demo's
`summary.json` and reports.

## Tests

`tests/integration/test_monitoring.py` covers:
- statistics properties;
- a no-shift control in a scenario without drift (no drift alerts at day 42
  or day 56);
- injected drift that alerts only on the shifted features;
- warm-up warnings and the immutability of references;
- freshness when batches stop arriving;
- `insufficient_data` for small samples;
- static, escaped reports;
- the `refresh` pipeline `monitor` task;
- `--fail-on` exit codes.
