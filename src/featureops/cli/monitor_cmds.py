"""``featureops monitor ...`` commands."""

from __future__ import annotations

from pathlib import Path

import typer

from featureops.cli.main import ConfigOpt, JsonOpt, app, emit, platform_from
from featureops.errors import InvalidInputError
from featureops.timeutil import parse_utc

monitor_app = typer.Typer(help="Data quality, freshness and drift monitoring.")
app.add_typer(monitor_app, name="monitor")


@monitor_app.command("reference")
def monitor_reference(
    dataset: str = typer.Option(..., "--dataset", help="Training dataset id."),
    split: str = typer.Option("test", "--split", help="train | validation | test | all"),
    bins: int = typer.Option(10, "--bins", min=2, max=50),
    config: Path | None = ConfigOpt,
    as_json: bool = JsonOpt,
) -> None:
    """Freeze a reference profile (bins, category sets, null rates) from a dataset split."""
    from featureops.monitoring.monitor import build_reference

    ref = build_reference(platform_from(config), dataset, split=split, bins=bins)
    out = {k: v for k, v in ref.items() if k != "profile"}
    lines = [f"reference={ref['reference_id']} rows={ref['rows']} split={split}"]
    lines += [f"WARNING: {w}" for w in ref["warnings"]]
    emit(out, as_json, "\n".join(lines))


@monitor_app.command("run")
def monitor_run(
    reference: str = typer.Option(..., "--reference"),
    generation: str | None = typer.Option(
        None, "--generation", help="Default: current generation."
    ),
    backfill: str | None = typer.Option(None, "--backfill", help="Monitor a backfill instead."),
    now: str | None = typer.Option(None, "--now", help="Evaluation time (UTC); default: now."),
    fail_on: str = typer.Option("never", "--fail-on", help="never | warn | alert"),
    config: Path | None = ConfigOpt,
    as_json: bool = JsonOpt,
) -> None:
    """Evaluate a window against a frozen reference; writes JSON/Markdown/HTML reports."""
    from featureops.monitoring.monitor import SEVERITY, run_monitor
    from featureops.monitoring.windows import backfill_window

    if fail_on not in ("never", "warn", "alert"):
        raise InvalidInputError("--fail-on must be never, warn or alert")
    if generation and backfill:
        raise InvalidInputError("use either --generation or --backfill")
    p = platform_from(config)
    window = backfill_window(p, backfill) if backfill else None
    rep = run_monitor(
        p,
        reference,
        generation_id=generation,
        window=window,
        now=parse_utc(now, field="now") if now else None,
    )
    obj = p.registry.get_object("monitor_report", rep.report_id).manifest
    lines = [
        f"report={rep.report_id} status={rep.status} counts={rep.counts}",
        *(f"  ALERT {c.category}/{c.name} {c.feature or ''} value={c.value}" for c in rep.alerts()),
        *(f"  reference warning: {w}" for w in rep.reference.get("warnings", [])),
        f"  html={obj['paths']['html']} (workspace-relative)",
    ]
    emit(obj, as_json, "\n".join(lines))
    if fail_on != "never" and SEVERITY[rep.status] >= SEVERITY[fail_on]:
        raise typer.Exit(code=1)
