# Next steps (session recovery)

On resume: `git status`, `git log --oneline -5`, `git ls-remote origin main`,
then `uv sync` and `uv run python scripts/ci.py`.

Next smallest task: milestones 12-14 as roadmap docs (Docker daemon not
running: Redis online adapter, MLflow/metadata adapters, Airflow DAG adapter;
interfaces and test plans only, nothing claimed as implemented). Then M15
benchmarks: measure first (the `allrev` CTE rescans every snapshot file per
observation batch); check free disk before the 100k/500k profiles.
