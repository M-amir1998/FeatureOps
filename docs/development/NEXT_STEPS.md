# Next steps (session recovery)

On resume: `git status`, `git log --oneline -5`, `git ls-remote origin main`,
then `uv sync` and `uv run python scripts/ci.py`.

Next smallest task: M15 benchmarks (`featureops bench`): measure first (the
`allrev` CTE rescans every snapshot file per observation batch); record CPU
clock and background load in the manifest (the dev host was observed at
1.3 GHz with 50-60% background load); check free disk before medium/large.
Then M16 Jenkinsfile + Dockerfile/compose (written, not executed), M17 docs,
M18 release readiness.
