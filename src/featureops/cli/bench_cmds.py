"""Benchmark command (synthetic workloads; see docs/benchmarks.md)."""

from __future__ import annotations

from pathlib import Path

import typer

from featureops.cli.main import DEFAULT_CONFIG, app

bench_app = typer.Typer(help="Reproducible local benchmarks on synthetic data.")
app.add_typer(bench_app, name="bench")


@bench_app.command("run")
def bench_run(
    profile: list[str] = typer.Option(
        ["small"], "--profile", help="tiny | small | medium | large (repeatable)."
    ),
    repeats: int = typer.Option(3, "--repeats", min=1, max=10),
    http: bool = typer.Option(True, "--http/--no-http", help="Loopback HTTP latency study."),
    out: Path = typer.Option(Path("results/bench"), "--out"),
    allow_large: bool = typer.Option(False, "--allow-large", help="Permit the large profile."),
    keep_workspace: bool = typer.Option(False, "--keep-workspace"),
    config: Path | None = typer.Option(None, "--config", "-c"),
) -> None:
    """Run benchmark profiles, each in its own process, and write a report."""
    from featureops.bench.runner import run_benchmarks

    cfg_path = config or DEFAULT_CONFIG
    command = "featureops bench run " + " ".join(
        [*(f"--profile {p}" for p in profile), f"--repeats {repeats}"]
        + ([] if http else ["--no-http"])
        + (["--allow-large"] if allow_large else [])
    )
    run_benchmarks(
        cfg_path,
        list(profile),
        repeats=repeats,
        http=http,
        out_root=out,
        allow_large=allow_large,
        keep=keep_workspace,
        command=command,
        log=typer.echo,
    )
