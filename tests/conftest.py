from __future__ import annotations

import os
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pytest

from featureops.config import DuckDBSettings
from featureops.ingest.snapshots import SnapshotStore
from featureops.paths import Workspace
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
