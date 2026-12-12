# Next steps (session recovery)

On resume: `git status`, `git log --oneline -5`, `git ls-remote origin main`,
then `uv sync` and `uv run python scripts/ci.py`.

Next smallest task: milestone 10 — monitoring: data quality, freshness/watermark lag, late arrivals, PSI (frozen bins from the training dataset), categorical TVD, missingness drift; drift window is days 49-56 of the demo (materialize a later generation as the current window); JSON/Markdown/HTML report; `featureops monitor run`; no-shift control.
