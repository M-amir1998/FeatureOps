"""Workspace layout and path policy.

All project-owned data lives below a single workspace root. Any path built
from metadata or user input is resolved and checked to stay inside that root
(rejecting ``..`` traversal and symlink escapes). Manifests store paths
relative to the root so they never leak host-specific directories.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from featureops.errors import InvalidInputError, PathPolicyError

IDENT_RE = re.compile(r"^[a-z][a-z0-9_]{0,62}$")
OBJECT_ID_RE = re.compile(r"^[a-z][a-z0-9_]{0,40}(@v[0-9]{1,6})?$|^[a-z]{2,6}_[0-9a-f]{8,64}$")


def validate_identifier(name: str, *, kind: str = "identifier") -> str:
    """Identifiers used as SQL columns, feature names, sources: lowercase snake case."""
    if not isinstance(name, str) or not IDENT_RE.match(name):
        raise InvalidInputError(
            f"invalid {kind} {name!r}: must match {IDENT_RE.pattern}", details={"kind": kind}
        )
    return name


def validate_object_id(value: str, *, kind: str = "id") -> str:
    if not isinstance(value, str) or not OBJECT_ID_RE.match(value):
        raise InvalidInputError(f"invalid {kind} {value!r}")
    return value


def safe_join(root: Path, *parts: str) -> Path:
    """Join ``parts`` under ``root`` and verify the resolved path stays inside it."""
    root_resolved = root.resolve()
    for part in parts:
        if not part or part.startswith(("/", "\\")) or ":" in part or "\x00" in part:
            raise PathPolicyError(f"unsafe path component {part!r}")
        if any(seg in ("..", "") for seg in re.split(r"[\\/]", part)):
            raise PathPolicyError(f"unsafe path component {part!r}")
    candidate = root_resolved.joinpath(*parts).resolve()
    if candidate != root_resolved and root_resolved not in candidate.parents:
        raise PathPolicyError("path escapes workspace root")
    return candidate


def to_relative(root: Path, path: Path) -> str:
    """POSIX-style path relative to the workspace root, for manifests."""
    resolved = path.resolve()
    root_resolved = root.resolve()
    if resolved != root_resolved and root_resolved not in resolved.parents:
        raise PathPolicyError("path is outside workspace root")
    return resolved.relative_to(root_resolved).as_posix()


@dataclass(frozen=True)
class Workspace:
    """Directory layout of one FeatureOps environment (one writer at a time)."""

    root: Path

    @classmethod
    def create(cls, root: Path) -> Workspace:
        ws = cls(root.resolve())
        for sub in (
            ws.sources_dir,
            ws.staging_dir,
            ws.datasets_dir,
            ws.artifacts_dir,
            ws.results_dir,
            ws.tmp_dir,
            ws.quarantine_dir,
            ws.backfills_dir,
        ):
            sub.mkdir(parents=True, exist_ok=True)
        return ws

    @property
    def registry_path(self) -> Path:
        return self.root / "registry.db"

    @property
    def online_path(self) -> Path:
        return self.root / "online.db"

    @property
    def lock_path(self) -> Path:
        return self.root / "writer.lock"

    @property
    def sources_dir(self) -> Path:
        return self.root / "sources"

    @property
    def staging_dir(self) -> Path:
        return self.root / "staging"

    @property
    def quarantine_dir(self) -> Path:
        return self.root / "quarantine"

    @property
    def datasets_dir(self) -> Path:
        return self.root / "datasets"

    @property
    def artifacts_dir(self) -> Path:
        return self.root / "artifacts"

    @property
    def results_dir(self) -> Path:
        return self.root / "results"

    @property
    def backfills_dir(self) -> Path:
        return self.root / "backfills"

    @property
    def tmp_dir(self) -> Path:
        return self.root / "tmp"

    def resolve(self, relative: str) -> Path:
        """Resolve a manifest-relative path safely."""
        return safe_join(self.root, *relative.split("/"))

    def rel(self, path: Path) -> str:
        return to_relative(self.root, path)
