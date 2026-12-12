# Next steps (session recovery)

On resume: `git status`, `git log --oneline -5`, `git ls-remote origin main`,
then `uv sync --frozen` and `uv run python scripts/ci.py`.

Done: M1-M11, M12-M14 as roadmap docs, M15 benchmarks, tzdata dependency
fix, M16 CI and deployment profiles (Jenkinsfile/Docker written, not run).

Next smallest task: M17 docs. `scripts/render_assets.py` (uncommitted draft)
regenerates docs/assets/{architecture,point_in_time,lineage,drift}.svg and
docs/assets/manifest.json from a fresh demo run. Then README rewrite with
numbers taken from result files, architecture/ADRs/API/runbooks,
SECURITY.md, CONTRIBUTING.md, docs/interview-guide.md; fix docs/benchmarks.md
(the seed is in metrics.json, not manifest.json); re-run the README
quickstart verbatim (`--clock-at` value). Then M18: fresh clone,
`uv sync --frozen && uv run python scripts/ci.py --all` as the one
uninterrupted run to quote, version bump in pyproject.toml and __init__.py
plus `uv lock`, tag v0.1.0 only if gates pass.

Free disk is 18.9 GiB (below the 20 GiB warning): keep generated data small;
do not run the large benchmark profile on this host.
