# Next steps (session recovery)

On resume: `git status`, `git log --oneline -5`, `git ls-remote origin main`,
then `uv sync` and `uv run python scripts/ci.py`.

Done: M1-M11, M12-M14 as roadmap docs, M15 benchmarks (results committed).

Next smallest task: M16. `scripts/ci.py` stages mirrored by a declarative
Jenkinsfile (each stage calls `scripts/ci.py --stage <name>`), Dockerfile
(non-root, multi-stage) and compose profiles. Write them, do not execute them
on a controller or Docker daemon (daemon not running); run the local CI
stages. Then M17 docs/README visuals, M18 release readiness (fresh clone,
version bump, tag only if gates pass).

Free disk is 19.7 GiB (below the 20 GiB warning): keep generated data small;
do not run the large benchmark profile on this host.
