# ADR 0003: One declarative transform specification for training and serving

Status: accepted, implemented in milestones 4-6.

## Context

Training/serving skew usually comes from two implementations of the same
feature: one in the offline pipeline and another in the online path.

## Decision

Features are declared in a constrained YAML DSL. The transforms are count,
distinct_count, sum, mean, min, max, latest, recency and ratio, with filters
and missing-value policies. Each compiles to one parameterized DuckDB SQL
implementation.

Materialization runs that same SQL with one observation per entity at
`t = k = as_of`. An independent pure-Python oracle implements the
semantics separately, and tests compare it with the SQL.

## Consequences

- Offline/online parity holds by construction, and the parity check and
  release gate verify it.
- No user-defined code in features. A new transform needs SQL, an oracle
  implementation and tests.
- Floating-point sums are evaluated in `event_id` order for bitwise
  reproducibility, at some cost to speed.
