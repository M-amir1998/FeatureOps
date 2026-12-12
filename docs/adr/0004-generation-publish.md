# ADR 0004: Online data is published as immutable generations

Status: accepted, implemented in milestone 6.

## Context

Updating online rows in place leaves readers seeing a mix of old and new
values during a refresh. It also makes rollback and audit impossible.

## Decision

A materialization writes a complete *generation* into staging. It verifies
the row count and checksum, then publishes by moving the feature set's
`current` pointer in one online-store transaction (compare-and-set).

- **Reads.** A request resolves one generation and reads all its keys inside
  one read transaction.
- **Rollback.** A rollback moves the pointer to a retained, complete
  generation.
- **Guards.** Generations never move backwards in `as_of` unless explicitly
  allowed. Serving rejects request times before `as_of`, because online time
  travel is not supported.

## Consequences

- There is never a partial publish. The previous generation serves until the
  switch.
- Storage holds at least two generations. `online prune` retires old ones,
  never the current, previous or deployment-pinned generations.
- The registry and the online store are separate databases. A crash between
  the publish and the registry update is repaired by a retry or by
  `online reconcile`.
