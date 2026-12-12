# ADR 0007: Redis, MLflow and Airflow are optional adapters, not dependencies

Status: accepted; adapters not implemented (roadmap).

## Context

Service integrations are common in MLOps stacks. They are also heavy on a
16 GB laptop, and easy to claim without testing.

## Decision

The core never requires a service. An integration ships as an adapter
behind an existing contract, and only together with tests that run against
the real service:

- Redis behind the online store contract;
- MLflow as a one-way export;
- Airflow as a DAG that calls the CLI.

Each concern keeps one authority.

## Consequences

- None of the three is implemented yet. Their designs and test plans are in
  [roadmap.md](../roadmap.md). Compose has no profiles for them, and CI
  reports their stages as SKIP.
- The README and status tables say "roadmap", not "supported".
