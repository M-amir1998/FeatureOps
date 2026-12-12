"""Environment checks. Reports only; never installs or mutates the machine."""

from __future__ import annotations

import importlib
import platform
import shutil
import socket
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

from featureops.config import FeatureOpsConfig

REQUIRED = ["duckdb", "pyarrow", "pydantic", "typer", "fastapi", "sklearn", "numpy", "yaml"]


@dataclass(frozen=True)
class Check:
    name: str
    status: str  # ok | warn | fail | info
    detail: str


def _dir_size(path: Path) -> int:
    total = 0
    if not path.exists():
        return 0
    for p in path.rglob("*"):
        if p.is_file() and not p.is_symlink():
            total += p.stat().st_size
    return total


def _tcp_probe(host: str, port: int, timeout: float = 0.3) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def run_doctor(cfg: FeatureOpsConfig | None) -> list[Check]:
    checks: list[Check] = []
    ver = sys.version_info
    ok_py = (ver.major, ver.minor) in {(3, 11), (3, 12)}
    checks.append(
        Check(
            "python",
            "ok" if ok_py else "fail",
            f"{platform.python_version()} ({platform.system()} {platform.machine()})",
        )
    )
    for mod in REQUIRED:
        try:
            m = importlib.import_module(mod)
            checks.append(Check(f"dep:{mod}", "ok", str(getattr(m, "__version__", "?"))))
        except ImportError as exc:
            checks.append(Check(f"dep:{mod}", "fail", f"not importable: {exc}"))
    if cfg is not None:
        root = cfg.root
        probe = root if root.exists() else root.parent
        while not probe.exists() and probe != probe.parent:
            probe = probe.parent
        free_gib = shutil.disk_usage(probe).free / 2**30
        status = "ok" if free_gib >= cfg.limits.min_free_disk_gib else "warn"
        checks.append(Check("disk_free", status, f"{free_gib:.1f} GiB free on workspace volume"))
        used_gib = _dir_size(root) / 2**30
        status = "ok" if used_gib <= cfg.limits.max_storage_gib else "warn"
        checks.append(
            Check(
                "workspace_storage",
                status,
                f"{used_gib:.3f} GiB used (budget {cfg.limits.max_storage_gib} GiB)",
            )
        )
        checks.append(
            Check(
                "feature_repo",
                "ok" if cfg.feature_repo.is_dir() else "fail",
                "present" if cfg.feature_repo.is_dir() else "missing",
            )
        )
        checks.append(
            Check(
                "duckdb_limits",
                "info",
                f"memory_limit={cfg.duckdb.memory_limit} threads={cfg.duckdb.threads}",
            )
        )
    redis_up = _tcp_probe("127.0.0.1", 6379)
    checks.append(
        Check(
            "optional:redis",
            "info",
            "reachable on 127.0.0.1:6379" if redis_up else "not reachable (optional)",
        )
    )
    return checks


def checks_as_dicts(checks: list[Check]) -> list[dict[str, str]]:
    return [asdict(c) for c in checks]
