# Next steps (session recovery)

On resume: `git status`, `git log --oneline -5`, `git ls-remote origin main`,
then `uv sync --frozen` and `uv run python scripts/ci.py`.

Done: M1-M11, M12-M14 as roadmap docs, M15 benchmarks, tzdata dependency
fix, M16 CI and deployment profiles (Jenkinsfile/Docker written, not run),
M17 docs and README figures (`uv run python scripts/render_assets.py`
regenerates them).

Next smallest task: M18 release readiness. Fresh clone into a temp dir,
`uv sync --frozen && uv run python scripts/ci.py --all` as the one
uninterrupted run to quote (test counts from its JUnit XML in reports/);
README quickstart verbatim; version bump to 0.1.0 in pyproject.toml and
src/featureops/__init__.py plus `uv lock`; tag v0.1.0 only if every
required stage passes.

Free disk is 18.9 GiB (below the 20 GiB warning): keep generated data small;
do not run the large benchmark profile on this host.
