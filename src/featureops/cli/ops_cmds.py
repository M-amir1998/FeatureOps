"""Operations commands: workspace integrity scan and incident timeline."""

from __future__ import annotations

from pathlib import Path

import typer

from featureops.cli.main import ConfigOpt, JsonOpt, app, emit, platform_from
from featureops.errors import IntegrityError
from featureops.timeutil import parse_utc


@app.command("verify")
def verify(config: Path | None = ConfigOpt, as_json: bool = JsonOpt) -> None:
    """Re-hash every registered artifact and check both SQLite stores (read-only)."""
    from featureops.integrity import verify_workspace

    rep = verify_workspace(platform_from(config))
    checked = ", ".join(f"{k}={v}" for k, v in sorted(rep.checked.items()))
    lines = [f"[{'OK' if rep.ok else 'FAIL'}] checked: {checked or 'nothing'}"]
    lines += [
        f"  {x['kind']} {x['id']}: {x['problem']}" + (f" ({x['path']})" if "path" in x else "")
        for x in rep.problems
    ]
    emit(rep.to_dict(), as_json, "\n".join(lines))
    if not rep.ok:
        raise typer.Exit(code=IntegrityError.exit_code)


@app.command("timeline")
def timeline(
    since: str | None = typer.Option(None, "--since", help="ISO-8601 UTC lower bound."),
    until: str | None = typer.Option(None, "--until", help="ISO-8601 UTC upper bound."),
    subject: str | None = typer.Option(None, "--subject", help="Filter by object/run id."),
    limit: int = typer.Option(500, "--limit", min=1, max=10_000),
    output: Path | None = typer.Option(None, "--output", help="Write Markdown to this file."),
    config: Path | None = ConfigOpt,
    as_json: bool = JsonOpt,
) -> None:
    """Ordered timeline of recorded events (audit log, online switches, pipeline tasks)."""
    from featureops.timeline import build_timeline, render_markdown

    tl = build_timeline(
        platform_from(config),
        since=parse_utc(since, field="since") if since else None,
        until=parse_utc(until, field="until") if until else None,
        subject=subject,
        limit=limit,
    )
    md = render_markdown(tl)
    if output is not None:
        output.write_text(md, encoding="utf-8")
    emit(tl.to_dict(), as_json, md)
