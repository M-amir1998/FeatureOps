# Architecture decision records

Short records of decisions that shape FeatureOps. Each states the context, the
decision and its consequences, including the costs.

| ADR | decision | status |
|---|---|---|
| [0001](0001-availability-cutoff.md) | Point-in-time visibility uses availability time, not only event time | accepted, implemented in milestone 5 |
| [0002](0002-immutable-snapshots.md) | Sources are immutable, content-addressed snapshots | accepted, implemented in milestone 3 |
| [0003](0003-one-transform-specification.md) | One declarative transform specification for training and serving | accepted, implemented in milestones 4-6 |
| [0004](0004-generation-publish.md) | Online data is published as immutable generations | accepted, implemented in milestone 6 |
| [0005](0005-single-writer.md) | One writer process per workspace | accepted, implemented in milestone 1 |
| [0006](0006-local-first-metadata.md) | Local SQLite registry is the metadata authority | accepted, implemented in milestone 4 |
| [0007](0007-optional-service-adapters.md) | Redis, MLflow and Airflow are optional adapters, not dependencies | accepted; adapters not implemented (roadmap) |
| [0008](0008-manual-release-gate.md) | Model release is a manual decision after automated gates | accepted, implemented in milestone 8 |
