# ADR 0006: Local SQLite registry is the metadata authority

Status: accepted, implemented in milestone 4.

## Context

Lineage, release state and audit need one authoritative store. Running
PostgreSQL or an MLflow server by default would make the core depend on
services.

## Decision

A SQLite registry inside the workspace is authoritative. It holds:

- immutable manifests keyed by kind and id;
- compare-and-set pointers (source heads, the deployment);
- object status;
- an append-only audit log;
- pipeline state.

Manifests store workspace-relative paths only.

## Consequences

- Zero services. Back up by copying the workspace while no writer runs.
- Single machine only. External tools would get a one-way export and never
  become a second authority ([roadmap](../roadmap.md)).
