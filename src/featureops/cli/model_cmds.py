"""Training, model release, serving, prediction, lineage and demo commands."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import typer

from featureops.cli.main import ConfigOpt, JsonOpt, app, emit, platform_from, resolve_config
from featureops.errors import InvalidInputError
from featureops.timeutil import parse_utc

model_app = typer.Typer(help="Model bundles: validate (gates), promote, rollback.")
lineage_app = typer.Typer(help="Lineage queries over registry manifests.")
demo_app = typer.Typer(help="Synthetic end-to-end demonstration.")
app.add_typer(model_app, name="model")
app.add_typer(lineage_app, name="lineage")
app.add_typer(demo_app, name="demo")


@app.command("train")
def train(
    observations: Path = typer.Option(..., "--observations", help="Parquet with labels."),
    feature_set: str = typer.Option(..., "--feature-set"),
    cutoff: str = typer.Option(..., "--cutoff", help="Training cutoff (ISO-8601 UTC)."),
    snapshot: str | None = typer.Option(None, "--snapshot"),
    seed: int = typer.Option(0, "--seed"),
    config: Path | None = ConfigOpt,
    as_json: bool = JsonOpt,
) -> None:
    """Build a point-in-time dataset, train CPU models and package a candidate bundle."""
    from featureops.training.dataset import build_training_dataset
    from featureops.training.model import create_bundle, train_models

    if not observations.is_file() or observations.suffix != ".parquet":
        raise InvalidInputError("observations must be an existing .parquet file")
    p = platform_from(config)
    reg = p.features.get(feature_set)
    snap = snapshot or p.snapshots.head(reg.definition.source)
    if snap is None:
        raise InvalidInputError("no snapshot available")
    ds = build_training_dataset(
        p.ws,
        p.registry,
        p.retriever,
        pq.read_table(observations),
        reg,
        snap,
        parse_utc(cutoff, field="cutoff"),
        seed=seed,
    )
    run = train_models(p.ws, p.registry, ds, seed=seed, threads=p.cfg.limits.cpu_threads)
    bundle = create_bundle(p.ws, p.registry, run.run_id)
    out = {
        "dataset_id": ds.dataset_id,
        "audit_passed": ds.manifest["audit"]["passed"],
        "run_id": run.run_id,
        "selected_model": run.manifest["selected_model"],
        "test": run.manifest["test"],
        "bundle_id": bundle["bundle_id"],
    }
    emit(
        out,
        as_json,
        f"dataset={ds.dataset_id} run={run.run_id} bundle={bundle['bundle_id']} "
        f"selected={run.manifest['selected_model']} test_pr_auc={run.manifest['test']['pr_auc']}",
    )


@model_app.command("list")
def model_list(config: Path | None = ConfigOpt, as_json: bool = JsonOpt) -> None:
    from featureops.serving.release import ReleaseManager

    rows = ReleaseManager(platform_from(config)).list_bundles()
    lines = [
        f"{'*' if r['active'] else ' '} {r['bundle_id']} {r['status']:10} {r['model']:12} "
        f"val_pr_auc={r['val_pr_auc']:.4f} {r['feature_set']}"
        for r in rows
    ]
    emit({"bundles": rows}, as_json, "\n".join(lines) or "(no bundles)")


@model_app.command("show")
def model_show(bundle_id: str, config: Path | None = ConfigOpt) -> None:
    from featureops.serving.release import ReleaseManager

    rm = ReleaseManager(platform_from(config))
    emit({"status": rm.status(bundle_id), **rm.bundle(bundle_id)}, True)


@model_app.command("validate")
def model_validate(
    bundle_id: str, config: Path | None = ConfigOpt, as_json: bool = JsonOpt
) -> None:
    """Run release gates; a passing candidate becomes 'validated'."""
    from featureops.serving.release import ReleaseManager

    rep = ReleaseManager(platform_from(config)).validate(bundle_id)
    lines = [f"{'PASS' if g.passed else 'FAIL'} {g.name}" for g in rep.gates]
    emit(
        rep.to_dict(), as_json, "\n".join(lines) + f"\noverall: {'PASS' if rep.passed else 'FAIL'}"
    )
    if not rep.passed:
        raise typer.Exit(code=9)


@model_app.command("promote")
def model_promote(
    bundle_id: str,
    reason: str = typer.Option("", "--reason"),
    actor: str | None = typer.Option(None, "--actor"),
    config: Path | None = ConfigOpt,
) -> None:
    """Atomically make a validated bundle the active deployment."""
    from featureops.serving.release import ReleaseManager

    emit(ReleaseManager(platform_from(config)).promote(bundle_id, actor=actor, reason=reason), True)


@model_app.command("rollback")
def model_rollback(
    to: str | None = typer.Option(None, "--to"),
    reason: str = typer.Option("", "--reason"),
    actor: str | None = typer.Option(None, "--actor"),
    config: Path | None = ConfigOpt,
) -> None:
    """Switch back to the previous (or a given) retained compatible bundle."""
    from featureops.serving.release import ReleaseManager

    emit(ReleaseManager(platform_from(config)).rollback(to, actor=actor, reason=reason), True)


@model_app.command("history")
def model_history(config: Path | None = ConfigOpt) -> None:
    from featureops.serving.release import ReleaseManager

    emit({"deployments": ReleaseManager(platform_from(config)).history()}, True)


def _clock_from(clock_at: str | None) -> Any:
    from featureops.timeutil import FixedClock, SystemClock

    return FixedClock(parse_utc(clock_at, field="clock_at")) if clock_at else SystemClock()


@app.command("predict")
def predict(
    keys: list[str] = typer.Argument(..., help="Entity key values (single-key entity)."),
    request_time: str | None = typer.Option(None, "--request-time"),
    clock_at: str | None = typer.Option(
        None, "--clock-at", help="Simulated 'now' for the synthetic demo timeline."
    ),
    config: Path | None = ConfigOpt,
) -> None:
    """Predict through the online path without HTTP (same service as the API)."""
    from featureops.platform import Platform
    from featureops.serving.predictor import PredictionService

    p = Platform(resolve_config(config), clock=_clock_from(clock_at))
    rt = parse_utc(request_time, field="request_time") if request_time else None
    emit(PredictionService(p).predict([[k] for k in keys], rt).to_dict(), True)


@app.command("serve")
def serve(
    host: str | None = typer.Option(None, "--host"),
    port: int | None = typer.Option(None, "--port"),
    clock_at: str | None = typer.Option(
        None, "--clock-at", help="Simulated 'now' for the synthetic demo timeline."
    ),
    config: Path | None = ConfigOpt,
) -> None:
    """Run the FastAPI service (localhost by default)."""
    import uvicorn

    from featureops.platform import Platform
    from featureops.serving.app import create_app

    cfg = resolve_config(config)
    token = os.environ.get(cfg.serving.auth_token_env) if cfg.serving.auth_token_env else None
    bind = host or cfg.serving.host
    if bind not in ("127.0.0.1", "localhost", "::1") and not token:
        raise InvalidInputError("refusing to bind a non-local address without an auth token")
    app_ = create_app(Platform(cfg, clock=_clock_from(clock_at)), auth_token=token)
    uvicorn.run(
        app_,
        host=bind,
        port=port or cfg.serving.port,
        workers=1,
        timeout_graceful_shutdown=5,
        log_level="info",
    )


@lineage_app.command("show")
def lineage_show(
    obj_id: str,
    mermaid: bool = typer.Option(False, "--mermaid", help="Print a Mermaid flowchart."),
    config: Path | None = ConfigOpt,
) -> None:
    """Show lineage of a snapshot/dataset/run/bundle/generation id."""
    from featureops.lineage import lineage_graph, to_mermaid

    graph = lineage_graph(platform_from(config), obj_id)
    if mermaid:
        typer.echo(to_mermaid(graph))
    else:
        emit(graph, True)
    if graph["problems"]:
        raise typer.Exit(code=8)


@demo_app.command("run")
def demo_run(
    reset: bool = typer.Option(False, "--reset", help="Delete the demo-owned workspace first."),
    config: Path | None = ConfigOpt,
    as_json: bool = JsonOpt,
) -> None:
    """Run the full P0 lifecycle on synthetic data and print real results."""
    from featureops.demo.run import run_demo

    cfg = resolve_config(config)
    summary = run_demo(cfg, reset=reset, log=(lambda s: None) if as_json else typer.echo)
    summary.pop("_platform", None)
    if as_json:
        typer.echo(json.dumps(summary, indent=2, default=str))
