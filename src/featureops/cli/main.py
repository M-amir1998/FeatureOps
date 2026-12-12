"""FeatureOps command line interface."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import typer

from featureops import __version__
from featureops.config import FeatureOpsConfig, load_config
from featureops.errors import FeatureOpsError

if TYPE_CHECKING:
    from featureops.platform import Platform

app = typer.Typer(
    name="featureops",
    help="CPU-first feature platform: point-in-time datasets, online store, model lifecycle.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)

DEFAULT_CONFIG = Path("configs/demo.yaml")
ConfigOpt = typer.Option(None, "--config", "-c", help="Path to config YAML.")
JsonOpt = typer.Option(False, "--json", help="Emit machine-readable JSON.")


def resolve_config(path: Path | None) -> FeatureOpsConfig:
    if path is None:
        env = os.environ.get("FEATUREOPS_CONFIG")
        path = Path(env) if env else DEFAULT_CONFIG
    return load_config(path)


def platform_from(path: Path | None) -> Platform:
    from featureops.platform import Platform

    return Platform(resolve_config(path))


def emit(data: Any, as_json: bool, human: str | None = None) -> None:
    if as_json or human is None:
        typer.echo(json.dumps(data, indent=2, sort_keys=True, default=str))
    else:
        typer.echo(human)


@app.command()
def version() -> None:
    """Print the FeatureOps version."""
    typer.echo(__version__)


@app.command()
def doctor(config: Path | None = ConfigOpt, as_json: bool = JsonOpt) -> None:
    """Check Python, dependencies, disk and optional services (read-only)."""
    from featureops.doctor import checks_as_dicts, run_doctor

    cfg: FeatureOpsConfig | None
    try:
        cfg = resolve_config(config)
    except FeatureOpsError as exc:
        typer.echo(f"config: {exc.message}", err=True)
        cfg = None
    checks = run_doctor(cfg)
    lines = [f"[{c.status.upper():4}] {c.name}: {c.detail}" for c in checks]
    emit({"checks": checks_as_dicts(checks)}, as_json, "\n".join(lines))
    if any(c.status == "fail" for c in checks):
        raise typer.Exit(code=1)


def _register_subcommands() -> None:
    from featureops.cli import (  # noqa: F401
        bench_cmds,
        model_cmds,
        monitor_cmds,
        online_cmds,
        ops_cmds,
        pipeline_cmds,
        registry_cmds,
    )


def main() -> None:
    """Console entry point with typed error handling and safe console encoding."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")
    _register_subcommands()
    try:
        app()
    except FeatureOpsError as exc:
        typer.echo(json.dumps(exc.to_dict(), default=str), err=True)
        sys.exit(exc.exit_code)


if __name__ == "__main__":
    main()
