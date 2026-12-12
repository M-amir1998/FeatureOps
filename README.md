# FeatureOps

CPU-first MLOps feature platform: point-in-time correct training datasets,
offline/online feature stores, versioned feature definitions, model lineage
and reproducible training-to-serving workflows. All demo data is synthetic.

> Status: development (`0.1.0.dev0`). The P0 vertical slice works end to end
> on a laptop CPU; see [PROJECT_STATUS.md](PROJECT_STATUS.md).

## Quickstart (Windows PowerShell or Linux shell)

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12 (uv can install it).

```
uv sync
uv run featureops doctor
uv run featureops demo run --reset      # full lifecycle on synthetic data (~15 s)
uv run pytest -q                        # core + e2e tests
```

The demo writes only to `.featureops/demo/` (gitignored, demo-owned marker
required for `--reset`).

Serve the demo model on localhost with the simulated demo clock:

```
uv run featureops serve --clock-at 2026-02-23T07:00:00Z
curl -X POST http://127.0.0.1:8765/v1/predict -H "content-type: application/json" \
     -d '{"entities":[{"key":["c00001"]}]}'
```

Docs: [temporal semantics](docs/temporal-semantics.md).
