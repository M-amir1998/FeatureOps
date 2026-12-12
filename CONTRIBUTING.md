# Contributing

## Setup

You need [uv](https://docs.astral.sh/uv/); it installs Python 3.12 if
necessary.

```bash
uv sync --frozen
uv run python scripts/ci.py            # the required CI stages, as Jenkins runs them
uv run python scripts/ci.py --list     # all stages
```

Faster loops while working:

```bash
uv run ruff format src tests scripts && uv run ruff check src tests scripts
uv run mypy
uv run pytest -q tests/unit tests/oracle    # seconds to minutes
uv run pytest -q                            # everything, several minutes on a laptop
```

## Rules for changes

- **Point-in-time semantics come first.** A new transform needs three
  things:
  - its SQL in `offline/historical.py`;
  - an independent implementation in `offline/oracle.py`;
  - oracle-agreement tests, including window bounds, corrections and late
    events.

  A change that alters existing semantics needs a new feature set version,
  never an in-place edit.
- **Identities are content-derived.** Never put timestamps, paths or random
  values into an identity. Operational fields (for example `ingested_at`)
  stay out of content hashes.
- **Writes are atomic and recoverable.** Stage, verify, then publish by
  compare-and-set. If you add a write path, add a failpoint and a case in
  `tests/reliability/test_failure_matrix.py`.
- **No untrusted code paths.**
  - No arbitrary SQL from inputs.
  - No pickle loading outside the verified artifact directory.
  - YAML goes through `featureops.yamlsafe`.
  - Paths go through `featureops.paths`.
- **Synthetic data only.** Never commit any of the following:
  - real data or credentials;
  - `.env` files, Parquet, databases or model binaries;
  - absolute paths from your machine.

  `uv run python scripts/precommit_check.py` checks the staged files.
- **CI is Jenkins plus local CI.** Do not add GitHub Actions workflows. New
  CI steps go into `scripts/ci.py` as a stage, and the Jenkinsfile calls them
  with `ci('<stage>')`.

## Claims in docs

Use the status words from [PROJECT_STATUS.md](PROJECT_STATUS.md): planned,
implemented, tested locally, tested in service profile, deployed.

- Numbers in docs come from committed result files, with the command that
  produced them.
- Mark figures as measured or conceptual in `docs/assets/manifest.json`, and
  regenerate them with `uv run python scripts/render_assets.py`.

## Commits

Use conventional commit prefixes (`feat`, `fix`, `perf`, `test`, `docs`,
`ci`, `chore`). Each commit should be one coherent change with its tests and
docs, so that it passes the required CI stages on its own.
