"""Explicit wiring of one FeatureOps environment (no global singletons).

One authoritative registry, one artifact root and one online adapter per
workspace. Components are created lazily and share an injectable clock.
"""

from __future__ import annotations

from functools import cached_property

from featureops.config import FeatureOpsConfig
from featureops.contracts.repo import Repo, load_repo
from featureops.ingest.snapshots import SnapshotStore
from featureops.paths import Workspace
from featureops.registry.features import FeatureRegistry
from featureops.registry.store import Registry
from featureops.timeutil import Clock, SystemClock


class Platform:
    def __init__(self, cfg: FeatureOpsConfig, clock: Clock | None = None) -> None:
        self.cfg = cfg
        self.clock: Clock = clock or SystemClock()
        self.ws = Workspace.create(cfg.root)

    @cached_property
    def registry(self) -> Registry:
        return Registry(self.ws.registry_path, clock=self.clock)

    @cached_property
    def snapshots(self) -> SnapshotStore:
        return SnapshotStore(self.ws, self.registry, self.cfg.duckdb, self.clock)

    @cached_property
    def features(self) -> FeatureRegistry:
        return FeatureRegistry(self.registry)

    def repo(self) -> Repo:
        return load_repo(self.cfg.feature_repo)
