# Benchmarks

All benchmark data is **synthetic**. The numbers below come from one Windows
laptop with other applications running. They describe this code on that
machine. They are not a claim about other hardware, about production scale,
or about network latency.

Committed run: [`results/bench/bench_20261212T151232Z/`](../results/bench/bench_20261212T151232Z/report.md)
(commit `1e41976`, clean tree). That folder holds the full report, the
manifest with the environment, and every metric in JSON and CSV.

## Reproduce

```bash
uv sync --frozen
uv run featureops bench run --profile small --profile medium --repeats 3
# -> results/bench/<run_id>/{manifest.json, metrics.json, metrics.csv, report.md, *.svg}
```

Each profile runs in its own process (`python -m featureops.bench.suite`)
inside a throwaway workspace under `.featureops/bench/<run_id>/`. The
workspace is deleted afterwards unless you pass `--keep-workspace`. The runner
refuses an output folder that already exists, so a run never overwrites
earlier results.

| profile | customers | days | events | observations | use |
|---|---|---|---|---|---|
| tiny | 200 | 30 | about 7,000 | about 1,300 | unit-test smoke only |
| small | 300 | 56 | 18,945 | 4,247 | default; includes the oracle study |
| medium | 1,500 | 56 | 97,346 | 21,665 | scale step, 5x small |
| large | 7,700 | 56 | about 500,000 (estimated, not run) | about 110,000 (estimated) | needs `--allow-large` and 25 GiB free disk |

## Method

- **Timer.** All timings use `time.perf_counter` (monotonic wall clock).
- **Repeats.** Offline retrieval runs 3 times. Its table shows the median and
  the min-max range.
- **Latency samples.** Each latency row shows its sample count `n` and its
  p50/p95/p99. Lookups and predictions are measured warm: the bundle is loaded
  and verified once before timing starts. Cold-start latency is not measured.
- **Fixed settings.** Seed 20261212. DuckDB is capped at 2 threads and
  1 GB of memory, and the model path at 2 CPU threads. The observation batch
  size is 50,000 by default; the batch study re-runs retrieval with
  2,000-row batches. `manifest.json` records the thread, memory and batch
  settings, plus the commit, package versions, CPU clock and background
  load. The seed and data shape of each profile are in that profile's
  `scenario` entry in `metrics.json`.
- **Point-in-time correctness (small only).** The SQL result for 300
  observations is compared value by value with the independent Python oracle
  (`featureops.offline.oracle`). A deliberately leaky "latest values" join is
  audited the same way. The oracle is quadratic, so it is only run where that
  comparison is fair.
- **Materialization.** The study times four steps:
  1. the initial publish;
  2. an exact replay, which should do no work;
  3. parity between the online values and offline retrieval on up to 1,000
     keys;
  4. an interrupted write. The `materialize.mid_write` failpoint is injected
     during a backwards materialization, then the retry is timed and the
     initial generation is restored.
- **HTTP.** A real uvicorn server runs on 127.0.0.1 with one worker. Client
  threads use `http.client` at 1, 4 and 8 concurrent connections. Each level
  sends 300 requests split evenly across the clients (8 clients send 37 each,
  296 in total).
  - **Same-process caveat.** The client threads run in the same Python
    process as the server, so they compete with it for the GIL. At higher
    concurrency this adds client overhead to the latency figures.
  - **Loopback only.** These numbers say nothing about real network
    latency.
- **Peak RSS** is the peak working set of the profile process
  (`K32GetProcessMemoryInfo` on Windows, `ru_maxrss` elsewhere).

## Environment of the committed run

| | |
|---|---|
| OS / CPU | Windows 11, Intel Core i5-1335U class (12 logical CPUs), 15.6 GiB RAM, no GPU |
| CPU at start | effective clock 1,872 MHz (base 1,300 MHz), **71% total load from other applications** |
| Software | Python 3.12.13, DuckDB 2.0.1, PyArrow 26.0.1, NumPy 2.5.5, scikit-learn 1.10.0 |
| Free disk | 19.7 GiB, below the project's 20 GiB warning threshold |

Background load and turbo clock both change during a run, so treat each
number as one observation on a busy laptop. With an idle machine, expect
lower latencies and less spread.

## Results

### Point-in-time correctness

| check (small) | result |
|---|---|
| SQL vs independent oracle | 3,900 values (300 observations x 13 features), **0 mismatches** |
| SQL rows that used a future event | 0 |
| Leaky latest-values join: rows that used a future event | 299 of 300 |
| Leaky join rows that disagree with the oracle | 300 of 300 |

The leaky join is the usual mistake of joining "the latest values" without an
as-of condition. The audit catches it on almost every row, while the
point-in-time query has no violations. Temporal leakage, the oracle and the
audit are described in [temporal-semantics.md](temporal-semantics.md).

### Offline retrieval

![Median point-in-time retrieval time for small and medium profiles, default batch size compared with 2,000-row batches](../results/bench/bench_20261212T151232Z/offline_retrieval.svg)

| profile | events | observations | retrieval median s (min-max) | rows/s | 2,000-row batches: median s |
|---|---|---|---|---|---|
| small | 18,945 | 4,247 | 0.87 (0.82-1.01) | 4,856 | 1.70 (3 batches) |
| medium | 97,346 | 21,665 | 2.72 (2.60-3.00) | 7,966 | 6.20 (11 batches) |

- **Scaling.** About 5x more events and 5x more observations took 3.1x
  longer, because fixed per-query overhead is spread over more rows.
- **Batching costs a full scan each time.** Every batch is one query, and each
  query re-reads every revision in every snapshot file (the `allrev` step in
  [historical.py](../src/featureops/offline/historical.py)). That full read is
  what keeps corrections correct. From these two runs, each extra batch adds
  about 0.35-0.4 s. This assumes a linear cost per batch, and the figure is
  derived from the table, not measured separately.
- **Advice.** Keep the default batch size unless memory forces you to
  split.

### Materialization

| profile | rows | initial s | replay | parity values / mismatches | interrupted write, retry s |
|---|---|---|---|---|---|
| small | 300 | 1.39 | no-op, `already_published` in 0.029 s | 3,900 / 0 | 2.75 |
| medium | 1,499 | 1.62 | no-op, `already_published` in 0.037 s | 13,000 / 0 | 3.59 |

A 5x larger generation took only 17% longer, so most of the publish time is
fixed cost. The fixed steps are the offline query, staging, checksum
verification and the compare-and-swap pointer switch. Their individual shares
were not profiled.

A replay recognises that the generation is already published and does no
work. After an interrupted write, the retry rewrites the staging generation.
The previously published generation keeps serving throughout.

### Online lookup and prediction, in-process

| profile | operation | n | p50 ms | p95 ms | p99 ms |
|---|---|---|---|---|---|
| medium | feature read, 1 key | 1000 | 5.46 | 11.58 | 14.34 |
| medium | feature read, 100 keys | 100 | 9.60 | 16.72 | 18.17 |
| medium | predict, 1 entity | 500 | 49.31 | 76.16 | 97.70 |
| medium | predict, 100 entities | 50 | 51.92 | 68.43 | 87.25 |

Predicting for 100 entities costs about the same as predicting for one, so
batching requests is nearly free. The 50 ms is therefore per-request work
(generation pin, freshness checks, feature read, model call) rather than
per-entity work. How it splits between those steps was not profiled. Small-profile values are in the full report and are close to
these.

### HTTP over loopback

![POST /v1/predict p50 and p99 latency at 1, 4 and 8 concurrent clients, medium profile](../results/bench/bench_20261212T151232Z/http_latency.svg)

| profile | endpoint | clients | n | p50 ms | p99 ms | req/s | errors |
|---|---|---|---|---|---|---|---|
| medium | predict | 1 | 300 | 57.66 | 130.19 | 16.5 | 0 |
| medium | predict | 4 | 300 | 155.97 | 342.25 | 23.1 | 0 |
| medium | predict | 8 | 296 | 236.18 | 901.51 | 26.4 | 0 |
| medium | features_retrieve | 1 | 300 | 23.62 | 56.02 | 38.1 | 0 |
| medium | features_retrieve | 8 | 296 | 75.91 | 212.87 | 99.5 | 0 |

- **Throughput ceiling.** Prediction throughput levels off at about 23-26
  requests/s. The service runs one worker, and the prediction path is
  CPU-bound Python, so extra clients mostly queue. Their p50 and p99 grow
  with the number of clients.
- **Feature retrieval** does less work per request and reaches about 100
  requests/s.
- **Errors.** No request failed at any concurrency level.
- **Single worker by design.** One worker matches the
  single-writer, local-first deployment. Scaling out would mean several
  read-only workers over the same SQLite online store, which has not been
  benchmarked.

### ML lifecycle

| profile | dataset rows | selected model | test PR-AUC (dummy) | test ROC-AUC | dataset build s | train s, all candidates |
|---|---|---|---|---|---|---|
| small | 3,873 | logreg_a10 | 0.354 (0.112) | 0.770 | 2.54 | 2.19 |
| medium | 19,824 | logreg_a10 | 0.314 (0.103) | 0.760 | 6.48 | 3.36 |

These metrics come from a synthetic churn task with a planted signal. They
show that the pipeline trains, evaluates and gates models end to end. They
say nothing about accuracy on real data. Every release gate passed in both
profiles.

### Resources

| profile | peak RSS MiB | workspace MiB |
|---|---|---|
| small | 258.9 | 2.5 |
| medium | 398.9 | 6.8 |

## Not measured, and why

- **The large profile (about 500,000 events).** Free disk was 19.7 GiB,
  below the project's 20 GiB threshold. The runner only starts `large` with
  `--allow-large` and at least 25 GiB free. The workspaces above are a few
  MiB, so the run itself would need far less than that; the threshold is a
  safety margin for the laptop, not an estimate of what `large` writes. To run
  it on a machine with enough free space:
  `uv run featureops bench run --profile large --allow-large --repeats 3`.
- **Redis versus local lookups.** There is no Redis adapter yet (see
  [roadmap.md](roadmap.md)). The benchmark makes no comparison it did not
  run.
- **16 concurrent clients, cold start, and stale rate under load.** These
  were not run. The stale-feature policy is tested for correctness in the
  integration tests, not under load.
- **DuckDB spill size.** Not measured. The whole process peaked below
  400 MiB, so DuckDB's 1 GB memory cap cannot have been reached.
- **Monitoring and reliability studies.** These live in
  [monitoring.md](monitoring.md) (drift detection on injected shifts) and
  [reliability.md](reliability.md) (failure matrix, recovery, corruption
  detection). They are correctness results rather than timings.
