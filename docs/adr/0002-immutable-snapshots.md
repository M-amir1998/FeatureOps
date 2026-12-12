# ADR 0002: Sources are immutable, content-addressed snapshots

Status: accepted, implemented in milestone 3.

## Context

Training datasets and online generations must be reproducible from the
inputs that produced them, and a crashed ingest must never leave readers
looking at half a batch.

## Decision

Ingest writes new event revisions as append-only Parquet segments.
A snapshot is a manifest listing segment files. Its id is an
order-independent fingerprint of the content hashes of all its revisions, so
the same events give the same snapshot however they were batched. Publishing
moves the source head pointer by compare-and-set in the registry. Readers
open only files listed in committed manifests.

## Consequences

- An identical retry is a no-op. The same `(event_id, revision)` with
  different content is a conflict.
- A correction is a new revision, never an edit.
- A crash before the commit leaves unreferenced files.
  `featureops snapshots reconcile` lists them, and `--apply` removes them.
- Storage only grows. Snapshot retention is not implemented.
