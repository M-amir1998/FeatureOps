# Next steps (session recovery)

On resume: `git status`, `git log --oneline -5`, `git ls-remote origin main`,
then `uv sync` and `uv run python scripts/ci.py`.

Next smallest task: milestone 11 — reliability: consolidate failure-injection matrix (ingest/materialize/pipeline/backfill failpoints, kill -9 subprocess cases), corrupted-artifact detection, disk-guard behaviour, security tests (path traversal, auth, payload limits, YAML limits), and a recorded incident timeline from registry audit events (`featureops timeline`). Then M12-14 roadmap docs, M15 benchmarks.
