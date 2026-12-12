"""Validated configuration loaded from YAML (``yaml.safe_load`` only).

Relative paths are resolved against the directory of the config file. No
secrets are stored in config; an API token is read from the environment
variable named by ``serving.auth_token_env``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from featureops.errors import InvalidInputError

MAX_CONFIG_BYTES = 256 * 1024


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class DuckDBSettings(_Strict):
    memory_limit: str = "1GB"
    threads: int = Field(default=2, ge=1, le=8)

    @field_validator("memory_limit")
    @classmethod
    def _mem(cls, v: str) -> str:
        import re

        if not re.match(r"^[1-9][0-9]{0,4}(MB|GB)$", v):
            raise ValueError("memory_limit must look like '512MB' or '2GB'")
        return v


class Limits(_Strict):
    observation_batch_size: int = Field(default=50_000, ge=100, le=1_000_000)
    online_write_batch: int = Field(default=5_000, ge=10, le=100_000)
    online_read_max_keys: int = Field(default=1_000, ge=1, le=10_000)
    max_request_entities: int = Field(default=500, ge=1, le=10_000)
    data_budget_gib: float = Field(default=2.0, gt=0, le=64)
    max_storage_gib: float = Field(default=5.0, gt=0, le=256)
    min_free_disk_gib: float = Field(default=20.0, ge=0)
    cpu_threads: int = Field(default=2, ge=1, le=64)  # native pools for training/inference


class ServingSettings(_Strict):
    host: str = "127.0.0.1"
    port: int = Field(default=8765, ge=1024, le=65535)
    auth_token_env: str | None = None
    stale_policy: Literal["reject", "flag"] = "reject"


class MonitoringSettings(_Strict):
    psi_warn: float = 0.10
    psi_alert: float = 0.25
    categorical_tvd_alert: float = 0.15
    null_rate_delta_alert: float = 0.10
    max_generation_age: str = "36h"
    max_source_lag: str = "30h"  # daily batches: 24h period + ingestion grace
    late_arrival_threshold: str = "2h"
    max_late_ratio: float = 0.30
    max_quarantine_ratio: float = 0.02
    min_sample_size: int = 200


class FeatureOpsConfig(_Strict):
    root: Path
    feature_repo: Path
    seed: int = 20261212
    duckdb: DuckDBSettings = DuckDBSettings()
    limits: Limits = Limits()
    serving: ServingSettings = ServingSettings()
    monitoring: MonitoringSettings = MonitoringSettings()
    config_path: Path | None = None

    @classmethod
    def from_mapping(cls, data: dict[str, Any], base_dir: Path) -> FeatureOpsConfig:
        data = dict(data)
        for key in ("root", "feature_repo"):
            if key in data and data[key] is not None:
                p = Path(str(data[key]))
                data[key] = (p if p.is_absolute() else base_dir / p).resolve()
        return cls.model_validate(data)


def load_config(path: Path) -> FeatureOpsConfig:
    if not path.is_file():
        raise InvalidInputError(f"config file not found: {path.name}")
    if path.stat().st_size > MAX_CONFIG_BYTES:
        raise InvalidInputError("config file too large")
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, dict):
        raise InvalidInputError("config root must be a mapping")
    try:
        cfg = FeatureOpsConfig.from_mapping(raw, path.parent.resolve())
    except ValueError as exc:  # pydantic.ValidationError subclasses ValueError
        raise InvalidInputError(f"invalid config: {exc}") from exc
    return cfg.model_copy(update={"config_path": path.resolve()})


def default_config(root: Path, feature_repo: Path, **overrides: Any) -> FeatureOpsConfig:
    return FeatureOpsConfig(root=root.resolve(), feature_repo=feature_repo.resolve(), **overrides)
