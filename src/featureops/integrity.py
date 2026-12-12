"""Workspace integrity scan (``featureops verify``), read-only.

Re-hashes every content-addressed artifact the registry references and checks
the two SQLite stores:

| object | check |
|---|---|
| registry, online store | SQLite ``PRAGMA quick_check`` (and that the file opens at all) |
| snapshot files | SHA-256 and Parquet row count vs the manifest (each file once) |
| datasets | SHA-256 of ``data.parquet`` |
| training runs, bundles | SHA-256 of the model file (no deserialization) |
| backfills | SHA-256 of every chunk file |
| published generations | rows re-checksummed vs generation record and registry |

The same checks also run where artifacts are consumed (snapshot verification
in the refresh pipeline, ``load_dataset``, ``load_bundle_model`` before any
unpickling, backfill chunk verification on resume); this command finds
damage before a consumer does. Model files are never loaded here.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pyarrow.parquet as pq

from featureops.errors import FeatureOpsError
from featureops.hashing import file_sha256

if TYPE_CHECKING:
    from featureops.platform import Platform


@dataclass
class IntegrityReport:
    checked: dict[str, int] = field(default_factory=dict)
    problems: list[dict[str, str]] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems

    def add(self, kind: str, obj_id: str, problem: str, path: str | None = None) -> None:
        item = {"kind": kind, "id": obj_id, "problem": problem}
        if path:
            item["path"] = path
        self.problems.append(item)

    def count(self, kind: str, n: int = 1) -> None:
        self.checked[kind] = self.checked.get(kind, 0) + n

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "checked": dict(self.checked), "problems": list(self.problems)}


def _quick_check(path: Path) -> str | None:
    """Return None if the SQLite file passes ``quick_check``, else a problem string."""
    try:
        conn = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True, timeout=10.0)
        try:
            row = conn.execute("PRAGMA quick_check").fetchone()
        finally:
            conn.close()
    except sqlite3.DatabaseError as exc:
        return f"unreadable: {type(exc).__name__}"
    if row is None or row[0] != "ok":
        return f"quick_check: {row[0] if row else 'no result'}"
    return None


def _check_file(
    p: Platform, rep: IntegrityReport, kind: str, obj_id: str, rel: str, sha256: str
) -> Path | None:
    rep.count(kind)
    try:
        path = p.ws.resolve(rel)
    except FeatureOpsError as exc:
        rep.add(kind, obj_id, f"unsafe path in manifest ({exc.code})")
        return None
    if not path.is_file():
        rep.add(kind, obj_id, "missing file", rel)
        return None
    if file_sha256(path) != sha256:
        rep.add(kind, obj_id, "checksum mismatch", rel)
        return None
    return path


def verify_workspace(p: Platform) -> IntegrityReport:
    rep = IntegrityReport()
    ws = p.ws
    if not ws.registry_path.exists():
        rep.add("registry", "registry.db", "missing")
        return rep
    problem = _quick_check(ws.registry_path)
    rep.count("registry")
    if problem:
        rep.add("registry", "registry.db", problem)
        return rep  # nothing below can be trusted without the registry

    reg = p.registry
    seen_files: set[str] = set()
    for snap_obj in reg.list_objects("snapshot"):
        rep.count("snapshot")
        for f in p.snapshots.get_snapshot(snap_obj.id).files:
            if f.path in seen_files:
                continue
            seen_files.add(f.path)
            path = _check_file(p, rep, "snapshot_file", snap_obj.id, f.path, f.sha256)
            if path is not None and pq.ParquetFile(path).metadata.num_rows != f.rows:
                rep.add("snapshot_file", snap_obj.id, "row count mismatch", f.path)

    for ds in reg.list_objects("dataset"):
        _check_file(p, rep, "dataset", ds.id, str(ds.manifest["path"]), ds.manifest["sha256"])
    for kind in ("training_run", "bundle"):
        for obj in reg.list_objects(kind):
            m = obj.manifest
            _check_file(p, rep, kind, obj.id, str(m["model_path"]), m["model_sha256"])
    for bf in reg.list_objects("backfill"):
        for chunk in bf.manifest.get("chunks", []):
            _check_file(p, rep, "backfill_chunk", bf.id, str(chunk["path"]), chunk["sha256"])

    if ws.online_path.exists():
        problem = _quick_check(ws.online_path)
        rep.count("online_store")
        if problem:
            rep.add("online_store", "online.db", problem)
            return rep
        for gen in p.online.list_generations():
            if gen.status != "published":
                continue  # staging is never served; retired rows are deleted by prune
            rep.count("generation")
            count, checksum = p.online.verify_generation(gen.generation_id)
            if count != gen.row_count or checksum != gen.checksum:
                rep.add("generation", gen.generation_id, "stored rows do not match checksum")
                continue
            gobj = reg.find_object("generation", gen.generation_id)
            if gobj is not None and gobj.manifest.get("checksum") not in (None, checksum):
                rep.add("generation", gen.generation_id, "registry checksum differs from store")
    return rep
