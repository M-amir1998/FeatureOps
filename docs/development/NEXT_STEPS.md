# Next steps (session recovery)

On resume: `git status`, `git log --oneline -5`, `git ls-remote origin main`,
then `uv sync` and `uv run python scripts/ci.py`.

Next smallest task: milestone 9 — pipeline DAG runner with durable task state, retries, idempotent task keys, resume; resumable chunked backfills with dry-run.
