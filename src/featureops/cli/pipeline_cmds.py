"""``featureops pipeline ...`` and ``featureops backfill ...`` commands."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import typer

from featureops.cli.main import ConfigOpt, JsonOpt, app, emit, platform_from
from featureops.errors import InvalidInputError
from featureops.timeutil import parse_utc

pipeline_app = typer.Typer(help="Durable local pipelines: run, status, resume, list.")
backfill_app = typer.Typer(help="Chunked, resumable offline backfills (never touch online).")
app.add_typer(pipeline_app, name="pipeline")
app.add_typer(backfill_app, name="backfill")


def _human(rep: dict[str, Any]) -> str:
    lines = [f"run={rep['run_id']} pipeline={rep['pipeline']} status={rep['status']}"]
    if rep.get("interrupted"):
        lines[0] += " (interrupted: no live writer; use `pipeline resume`)"
    for t in rep["tasks"]:
        extra = f" reused_from={t['reused_from']}" if t.get("reused_from") else ""
        err = f" error={t['error']}" if t.get("error") and t["status"] != "succeeded" else ""
        lines.append(f"  {t['task']:<16} {t['status']:<16} attempts={t['attempts']}{extra}{err}")
    return "\n".join(lines)


def _exit_for(rep: dict[str, Any]) -> None:
    if rep["status"] == "failed":
        raise typer.Exit(code=1)


@pipeline_app.command("run")
def pipeline_run(
    name: str = typer.Argument(..., help="refresh | train"),
    feature_set: str = typer.Option(..., "--feature-set"),
    snapshot: str | None = typer.Option(None, "--snapshot", help="Default: source head."),
    as_of: str | None = typer.Option(None, "--as-of", help="refresh: default = watermark."),
    observations: Path | None = typer.Option(None, "--observations", help="train: .parquet"),
    cutoff: str | None = typer.Option(None, "--cutoff", help="train: training cutoff (UTC)."),
    seed: int = typer.Option(0, "--seed"),
    config: Path | None = ConfigOpt,
    as_json: bool = JsonOpt,
) -> None:
    """Create (or continue) a run; identical parameters address the same run."""
    from featureops.pipelines.definitions import (
        build_refresh,
        build_train,
        refresh_params,
        train_params,
    )
    from featureops.pipelines.runner import PipelineRunner

    p = platform_from(config)
    if name == "refresh":
        spec = build_refresh(
            refresh_params(
                p,
                feature_set,
                snapshot_id=snapshot,
                as_of=parse_utc(as_of, field="as_of") if as_of else None,
            )
        )
    elif name == "train":
        if observations is None or cutoff is None:
            raise InvalidInputError("train requires --observations and --cutoff")
        spec = build_train(
            train_params(
                p,
                feature_set,
                observations,
                parse_utc(cutoff, field="cutoff"),
                snapshot_id=snapshot,
                seed=seed,
            )
        )
    else:
        raise InvalidInputError(f"unknown pipeline {name!r} (refresh | train; see `backfill`)")
    rep = PipelineRunner(p).run(spec).to_dict()
    emit(rep, as_json, _human(rep))
    _exit_for(rep)


@pipeline_app.command("status")
def pipeline_status(
    run_id: str = typer.Argument(...),
    config: Path | None = ConfigOpt,
    as_json: bool = JsonOpt,
) -> None:
    from featureops.pipelines.runner import PipelineRunner

    rep = PipelineRunner(platform_from(config)).status(run_id).to_dict()
    emit(rep, as_json, _human(rep))


@pipeline_app.command("resume")
def pipeline_resume(
    run_id: str = typer.Argument(...),
    config: Path | None = ConfigOpt,
    as_json: bool = JsonOpt,
) -> None:
    """Continue an interrupted or failed run with its frozen parameters."""
    from featureops.pipelines.definitions import builders
    from featureops.pipelines.runner import PipelineRunner

    p = platform_from(config)
    runner = PipelineRunner(p)
    current = runner.status(run_id)
    build = builders().get(current.pipeline)
    if build is None:
        raise InvalidInputError(f"no builder for pipeline {current.pipeline}")
    rep = runner.resume(run_id, build).to_dict()
    emit(rep, as_json, _human(rep))
    _exit_for(rep)


@pipeline_app.command("list")
def pipeline_list(
    pipeline: str | None = typer.Option(None, "--pipeline"),
    config: Path | None = ConfigOpt,
    as_json: bool = JsonOpt,
) -> None:
    from featureops.pipelines.runner import PipelineRunner

    runs = PipelineRunner(platform_from(config)).list_runs(pipeline)
    emit(
        {"runs": runs},
        as_json,
        "\n".join(
            f"{r['run_id']} {r['pipeline']:<9} {r['status']:<10} {r['updated_at']}" for r in runs
        )
        or "no pipeline runs",
    )


@backfill_app.command("run")
def backfill_run(
    feature_set: str = typer.Option(..., "--feature-set"),
    start: str = typer.Option(..., "--start"),
    end: str = typer.Option(..., "--end"),
    step: str = typer.Option("1d", "--step"),
    mode: str = typer.Option("as_known", "--mode", help="as_known | as_revised"),
    chunk_points: int = typer.Option(7, "--chunk-points"),
    snapshot: str | None = typer.Option(None, "--snapshot"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Estimate only; write nothing."),
    config: Path | None = ConfigOpt,
    as_json: bool = JsonOpt,
) -> None:
    """Evaluate a feature set at a series of as_of points into offline Parquet chunks."""
    from featureops.pipelines.backfill import backfill_params, build_backfill, plan
    from featureops.pipelines.runner import PipelineRunner

    p = platform_from(config)
    params = backfill_params(
        p,
        feature_set,
        parse_utc(start, field="start"),
        parse_utc(end, field="end"),
        step=step,
        mode=mode,
        chunk_points=chunk_points,
        snapshot_id=snapshot,
    )
    if dry_run:
        est = plan(p, params)
        emit(
            est,
            as_json,
            f"[dry-run] backfill={est['backfill_id']} run={est['run_id']} "
            f"points={est['time_points']} chunks={est['chunks']} "
            f"rows<={est['rows_upper_bound']} "
            f"~{est['estimated_uncompressed_bytes'] / 2**20:.1f} MiB uncompressed (estimate); "
            f"completed={len(est['completed_tasks'])}; online store untouched",
        )
        return
    rep = PipelineRunner(p).run(build_backfill(params)).to_dict()
    emit(rep, as_json, _human(rep))
    _exit_for(rep)
