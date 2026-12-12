"""Run benchmark profiles, each in a child process, and write the outputs.

Outputs go to ``<out>/<run_id>/``: ``manifest.json`` (environment, settings,
command, skipped or failed profiles), ``metrics.json``, ``metrics.csv``,
``report.md`` and SVG charts. Workspaces live under the config's data
directory (``<root>/../bench/<run_id>/``) and are deleted afterwards unless
``keep`` is set.
"""

from __future__ import annotations

import datetime as dt
import json
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

from featureops.bench.env import environment
from featureops.bench.report import write_outputs
from featureops.bench.suite import PROFILES, BenchConfig
from featureops.config import load_config
from featureops.errors import InvalidInputError

REPO_ROOT = Path(__file__).resolve().parents[3]
LARGE_EXTRA_GIB = 5.0


def _free_gib(path: Path) -> float:
    probe = path
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    return shutil.disk_usage(probe).free / 2**30


def _redact(text: str) -> str:
    for p in sorted({str(REPO_ROOT), str(Path.home()), REPO_ROOT.as_posix(),
                     Path.home().as_posix()}, key=len, reverse=True):  # fmt: skip
        text = text.replace(p, "<path>")
    return text


def run_benchmarks(
    config_path: Path,
    profiles: list[str],
    *,
    repeats: int = 3,
    http: bool = True,
    out_root: Path = Path("results/bench"),
    allow_large: bool = False,
    keep: bool = False,
    command: str = "",
    log: Callable[[str], None] = print,
    bench_overrides: dict[str, Any] | None = None,
) -> tuple[Path, dict[str, Any]]:
    unknown = [p for p in profiles if p not in PROFILES]
    if unknown:
        raise InvalidInputError(f"unknown benchmark profile(s): {unknown}")
    if not 1 <= repeats <= 10:
        raise InvalidInputError("repeats must be between 1 and 10")
    cfg = load_config(config_path)
    started = dt.datetime.now(dt.UTC)
    run_id = "bench_" + started.strftime("%Y%m%dT%H%M%SZ")
    bench_root = cfg.root.parent / "bench" / run_id
    env = environment(REPO_ROOT)
    results: dict[str, Any] = {}
    skipped: list[dict[str, Any]] = []
    min_free = cfg.limits.min_free_disk_gib
    disk: dict[str, float] = {}
    try:
        for prof in profiles:
            free = _free_gib(cfg.root)
            disk[prof] = round(free, 2)
            if prof == "large" and not allow_large:
                skipped.append({"profile": prof, "reason": "requires --allow-large"})
                continue
            if prof == "large" and free < min_free + LARGE_EXTRA_GIB:
                skipped.append(
                    {
                        "profile": prof,
                        "reason": f"free disk {free:.1f} GiB is below "
                        f"{min_free + LARGE_EXTRA_GIB:.0f} GiB",
                    }
                )
                continue
            if free < min_free:
                log(f"[bench] warning: free disk {free:.1f} GiB is below {min_free:.0f} GiB")
            bc = BenchConfig(profile=prof, repeats=repeats, http=http, **(bench_overrides or {}))
            out_json = bench_root / f"{prof}.json"
            out_json.parent.mkdir(parents=True, exist_ok=True)
            cmd = [
                sys.executable,
                "-m",
                "featureops.bench.suite",
                "--config",
                str(config_path),
                "--root",
                str(bench_root / prof),
                "--out",
                str(out_json),
                "--bench",
                json.dumps(asdict(bc)),
            ]
            if keep:
                cmd.append("--keep")
            log(f"[bench] {prof}: {PROFILES[prof]} repeats={repeats} http={http}")
            t0 = time.perf_counter()
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=3600, check=False)
            wall = time.perf_counter() - t0
            if proc.returncode != 0 or not out_json.exists():
                tail = [ln for ln in proc.stderr.strip().splitlines() if ln.strip()][-1:]
                skipped.append(
                    {
                        "profile": prof,
                        "reason": "failed: " + _redact(tail[0] if tail else "no output"),
                    }
                )
                log(f"[bench] {prof}: FAILED ({skipped[-1]['reason']})")
                continue
            res = json.loads(out_json.read_text(encoding="utf-8"))
            res["profile_wall_seconds"] = round(wall, 2)
            results[prof] = res
            log(f"[bench] {prof}: done in {wall:.1f} s")
    finally:
        if not keep:
            shutil.rmtree(bench_root, ignore_errors=True)
    manifest = {
        "run_id": run_id,
        "created_at_utc": started.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "synthetic_data": True,
        "command": command,
        "environment": env,
        "settings": {
            "duckdb": cfg.duckdb.model_dump(),
            "cpu_threads": cfg.limits.cpu_threads,
            "observation_batch_size": cfg.limits.observation_batch_size,
            "online_write_batch": cfg.limits.online_write_batch,
        },
        "profiles_requested": profiles,
        "profiles_completed": list(results),
        "profile_shapes": {p: PROFILES[p] for p in profiles},
        "skipped": skipped,
        "free_disk_gib_before_profile": disk,
        "repeats": repeats,
        "notes": [
            "Timings are wall-clock (time.perf_counter) on one machine with other "
            "applications running; see environment.cpu_at_start.",
            "Peak RSS is the profile process's peak working set (Windows) or ru_maxrss.",
            "HTTP numbers are loopback only; they say nothing about network latency.",
        ],
    }
    out_dir = out_root / run_id
    files = write_outputs(out_dir, manifest, results)
    log(f"[bench] wrote {', '.join(files)} to {out_dir.as_posix()}")
    return out_dir, manifest
