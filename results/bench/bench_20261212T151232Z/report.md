# Benchmark run `bench_20261212T151232Z`

Synthetic data. Local measurements on one machine; not a claim about any other hardware or about production scale.

- Commit: `1e4197644001`
- Host: Windows-11, Intel64 Family 6 Model 186 Stepping 3, GenuineIntel, 12 logical CPUs, 15.6 GiB RAM
- CPU at start: effective clock 1872 MHz (base 1300 MHz), 71% total load (other applications were running; background load affects every number)
- Python 3.12.13, DuckDB 2.0.1, scikit-learn 1.10.0; DuckDB {'memory_limit': '1GB', 'threads': 2}; cpu_threads=2
- Command: `featureops bench run --profile small --profile medium --repeats 3`

## Offline point-in-time retrieval

| profile | events | snapshot files | observations | ingest s (all batches) | retrieval median s (min-max) | rows/s | 2,000-row batches: median s (batches) |
|---|---|---|---|---|---|---|---|
| small | 18,945 | 63 | 4,247 | 19.32 | 0.87 (0.82-1.01) | 4,856 | 1.70 (3) |
| medium | 97,346 | 65 | 21,665 | 33.52 | 2.72 (2.60-3.00) | 7,966 | 6.20 (11) |

## Point-in-time correctness

| profile | observations | values compared | SQL vs oracle mismatches | SQL rows with future events | leaky join rows with future events | leaky rows disagreeing with oracle |
|---|---|---|---|---|---|---|
| small | 300 | 3,900 | 0 | 0 | 299 | 300 |

## Materialization

| profile | rows | initial s | rows/s | replay | parity values / mismatches | interrupted write: retry s |
|---|---|---|---|---|---|---|
| small | 300 | 1.39 | 216 | already_published (0.029 s) | 3,900 / 0 | 2.75 |
| medium | 1,499 | 1.62 | 923 | already_published (0.037 s) | 13,000 / 0 | 3.59 |

## Online lookup and prediction (in-process)

| profile | operation | n | p50 ms | p95 ms | p99 ms |
|---|---|---|---|---|---|
| small | feature read, 1 key | 1000 | 6.37 | 12.44 | 17.14 |
| small | feature read, 100 keys | 100 | 9.25 | 17.60 | 19.05 |
| small | predict, 1 entity | 500 | 48.43 | 74.11 | 95.09 |
| small | predict, 100 entities | 50 | 56.44 | 82.69 | 86.79 |
| medium | feature read, 1 key | 1000 | 5.46 | 11.58 | 14.34 |
| medium | feature read, 100 keys | 100 | 9.60 | 16.72 | 18.17 |
| medium | predict, 1 entity | 500 | 49.31 | 76.16 | 97.70 |
| medium | predict, 100 entities | 50 | 51.92 | 68.43 | 87.25 |

## HTTP over loopback (127.0.0.1)

| profile | endpoint | clients | n | p50 ms | p95 ms | p99 ms | req/s | errors |
|---|---|---|---|---|---|---|---|---|
| small | predict | 1 | 300 | 59.32 | 90.51 | 135.76 | 16.2 | 0 |
| small | predict | 4 | 300 | 167.67 | 303.70 | 350.40 | 22.4 | 0 |
| small | predict | 8 | 296 | 285.30 | 881.75 | 1,125.35 | 21.6 | 0 |
| small | features_retrieve | 1 | 300 | 27.42 | 45.96 | 50.88 | 34.1 | 0 |
| small | features_retrieve | 4 | 300 | 41.89 | 78.90 | 98.17 | 82.5 | 0 |
| small | features_retrieve | 8 | 296 | 78.84 | 123.42 | 209.40 | 95.6 | 0 |
| medium | predict | 1 | 300 | 57.66 | 88.68 | 130.19 | 16.5 | 0 |
| medium | predict | 4 | 300 | 155.97 | 282.35 | 342.25 | 23.1 | 0 |
| medium | predict | 8 | 296 | 236.18 | 675.60 | 901.51 | 26.4 | 0 |
| medium | features_retrieve | 1 | 300 | 23.62 | 43.14 | 56.02 | 38.1 | 0 |
| medium | features_retrieve | 4 | 300 | 40.70 | 73.34 | 96.54 | 88.3 | 0 |
| medium | features_retrieve | 8 | 296 | 75.91 | 114.51 | 212.87 | 99.5 | 0 |

## ML lifecycle (synthetic task)

| profile | dataset rows | selected | test PR-AUC (dummy) | test ROC-AUC | dataset build s | train s (all candidates) | gates |
|---|---|---|---|---|---|---|---|
| small | 3,873 | logreg_a10 | 0.354 (0.112) | 0.770 | 2.54 | 2.19 | passed |
| medium | 19,824 | logreg_a10 | 0.314 (0.103) | 0.760 | 6.48 | 3.36 | passed |

## Resources

| profile | peak RSS MiB (process) | workspace MiB |
|---|---|---|
| small | 258.9 | 2.5 |
| medium | 398.9 | 6.8 |
