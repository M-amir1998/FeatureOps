# ADR 0005: One writer process per workspace

Status: accepted, implemented in milestone 1.

## Context

Ingest, registration, materialization, promotion and pipeline runs all
change shared state. Supporting concurrent writers would need distributed
locking or a server database. Neither fits a laptop-first core.

## Decision

Writers take an OS byte-range lock on `writer.lock`. The lock is released
automatically if the process dies, and it is re-entrant per thread within a
process. Readers (serving, retrieval, reports) never take it. Both SQLite
databases run in WAL mode.

## Consequences

- Correctness arguments stay simple, and crash recovery is local.
- Two materializations or ingests cannot run at once. A second writer waits
  and then fails with `lock_timeout`.
- CI uses `disableConcurrentBuilds()` for the same reason.
- Scaling out writers is out of scope. Read-only API replicas over one online
  store have not been tested.
