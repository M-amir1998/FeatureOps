# Next steps (session recovery)

On resume: `git status`, `git log --oneline -5`, `git ls-remote origin main`,
then `uv sync` and `uv run python scripts/ci.py`.

Next smallest task: milestone 3 — synthetic generator, Parquet segments, snapshot manifests, idempotent ingest, staged publish + restart tests.
