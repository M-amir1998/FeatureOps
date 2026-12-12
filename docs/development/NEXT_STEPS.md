# Next steps (session recovery)

On resume: `git status`, `git log --oneline -5`, `git ls-remote origin main`,
then `uv sync` and `uv run python scripts/ci.py`.

Next smallest task: milestone 2 — typed contracts for entities (ordered typed
key fields, unambiguous canonical encoding), source schemas (event_id,
revision, event_time, available_at, ingested_at, payload fields), observation
rows and timestamp-ordering validation.
