# Next steps (session recovery)

On resume: `git status`, `git log --oneline -5`, `git ls-remote origin main`,
then `uv sync` and `uv run python scripts/ci.py`.

Next smallest task: milestone 6 — SQLite online store (generations, atomic pointer publish, freshness), materializer reusing historical SQL, parity tests, crash recovery.
