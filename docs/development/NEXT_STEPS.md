# Next steps (session recovery)

On resume: `git status`, `git log --oneline -5`, `git ls-remote origin main`,
then `uv sync --frozen` and `uv run python scripts/ci.py`.

Done: M1-M18. Version 0.1.0 is tagged `v0.1.0` after one uninterrupted
`scripts/ci.py --all` run in a fresh clone (PROJECT_STATUS row 18).
Redis, MLflow and Airflow adapters are roadmap only.

Next smallest tasks, each needing something this host lacks or approval:

1. Run the Jenkinsfile on a Jenkins controller (needs the owner's
   approval and a controller; never executed so far).
2. Start a Docker daemon and run `uv run python scripts/ci.py --stage image`.
3. Run `scripts/ci.py --all` on Linux.
4. Install gitleaks and re-run `scripts/ci.py --stage scan`.
5. Run the large benchmark profile on a host with more than 20 GiB free.
6. Implement an adapter from docs/roadmap.md (Redis first).

Free disk is 18.8 GiB (below the 20 GiB warning): keep generated data small;
do not run the large benchmark profile on this host.
