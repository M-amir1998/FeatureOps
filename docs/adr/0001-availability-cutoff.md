# ADR 0001: Point-in-time visibility uses availability time, not only event time

Status: accepted, implemented in milestone 5.

## Context

Events become known after they happen. Batches arrive late and corrections
rewrite past events. A join on event time alone (`event_time <= t`) uses
information that did not exist at prediction time. Offline metrics then
look better than anything serving can reproduce.

## Decision

Every event revision carries `available_at`, the time the platform could
first have known it. Every observation carries a prediction time `t` and a
knowledge cutoff `k`, which defaults to `t`. A revision is **visible** if:

- its `available_at <= k`; and
- no higher revision of the same `event_id` is visible at `k`.

Windows apply to `event_time`, over `(t - window, t]`. Retrieval mode
`as_known` is the default and the only mode allowed for training datasets.
Mode `as_revised` (latest revisions) exists for analysis and backfills, and
is labelled as such.

## Consequences

- Producers must supply a trustworthy `available_at`. Ingest checks it
  against the ingest clock (`max_ingest_clock_skew`) and quarantines
  violations.
- Revision visibility must consider every revision in every snapshot file,
  so the query cannot prune files by event time. This costs time
  ([benchmarks](../benchmarks.md#offline-retrieval)), and it fixed a real
  bug where pruning resurrected superseded revisions.
- A reproducible read needs `k <= ` the snapshot's availability watermark.
  Dataset builds and materialization refuse cutoffs past it.
