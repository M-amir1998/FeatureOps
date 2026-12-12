from __future__ import annotations

import datetime as dt
import os
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pytest

from featureops.config import DuckDBSettings
from featureops.demo.generator import ScenarioConfig, SyntheticData, source_schema
from featureops.ingest.snapshots import SnapshotStore
from featureops.paths import Workspace
from featureops.platform import Platform
from featureops.registry.store import Registry
from featureops.timeutil import FixedClock
from tests.helpers import ts


@dataclass
class Env:
    ws: Workspace
    registry: Registry
    clock: FixedClock
    snapshots: SnapshotStore


def make_env(root: Path) -> Env:
    ws = Workspace.create(root)
    clock = FixedClock(ts(1000))
    registry = Registry(ws.registry_path, clock=clock)
    snaps = SnapshotStore(ws, registry, DuckDBSettings(memory_limit="256MB", threads=1), clock)
    return Env(ws, registry, clock, snaps)


@pytest.fixture
def env(tmp_path: Path) -> Env:
    return make_env(tmp_path / "ws")


@pytest.fixture(autouse=True)
def _no_failpoints(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.delenv("FEATUREOPS_FAILPOINTS", raising=False)
    yield
    os.environ.pop("FEATUREOPS_FAILPOINTS", None)


def make_platform(root: Path, clock: FixedClock | None = None) -> Platform:
    from featureops.config import default_config

    repo_dir = Path(__file__).resolve().parents[1] / "feature_repo"
    cfg = default_config(root, repo_dir, duckdb=DuckDBSettings(memory_limit="512MB", threads=2))
    return Platform(cfg, clock=clock or FixedClock(ts(0)))


def small_scenario() -> ScenarioConfig:
    return ScenarioConfig(n_customers=60, days=24, obs_start_day=7, obs_fraction=0.5)


def ingest_until(p: Platform, data: SyntheticData, until: dt.datetime) -> str | None:
    """Ingest generated daily batches whose ingestion time is <= ``until``."""
    assert isinstance(p.clock, FixedClock)
    schema = source_schema()
    head = p.snapshots.head(schema.source_id)
    for b in data.batches:
        if b.ingest_at > until:
            break
        p.clock.set(b.ingest_at)
        rep = p.snapshots.ingest(schema, b.table, watermark=b.watermark)
        head = rep.snapshot_id
    p.clock.set(until)
    return head
