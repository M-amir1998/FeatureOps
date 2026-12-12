# Next steps (session recovery)

On resume: `git status`, `git log --oneline -5`, `git ls-remote origin main`,
then `uv sync` and `uv run python scripts/ci.py`.

Next smallest task: M15 benchmarks (`featureops bench`): measure first (the
`allrev` CTE rescans every snapshot file per observation batch); record
effective CPU clock and background load in the manifest (the dev host had
50-60% background load from other applications during the M11 test run); check free disk before medium/large.
Then M16 Jenkinsfile + Dockerfile/compose (written, not executed), M17 docs,
M18 release readiness.
