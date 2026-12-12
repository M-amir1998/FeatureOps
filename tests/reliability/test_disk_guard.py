"""Disk guards: doctor warning threshold and the pre-write free-space check.

``shutil.disk_usage`` is replaced by a stub; nothing here fills a disk.
"""

from __future__ import annotations

import shutil
from collections import namedtuple
from pathlib import Path

import pytest

from featureops import doctor as doctor_mod
from featureops import fsutil
from featureops.config import default_config
from featureops.demo.generator import source_schema
from featureops.errors import InsufficientDiskError
from featureops.pipelines.runner import PipelineRunner
from tests.reliability import scenario as sc

GiB = 2**30
Usage = namedtuple("Usage", "total used free")


def _fake(free: int) -> object:
    return lambda _p: Usage(500 * GiB, 500 * GiB - free, free)


@pytest.mark.parametrize(("free_gib", "status"), [(19.9, "warn"), (20.0, "ok"), (25.0, "ok")])
def test_doctor_warns_below_the_free_disk_threshold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, free_gib: float, status: str
) -> None:
    cfg = default_config(tmp_path / "ws", Path(__file__).resolve().parents[2] / "feature_repo")
    assert cfg.limits.min_free_disk_gib == 20
    monkeypatch.setattr(doctor_mod.shutil, "disk_usage", _fake(int(free_gib * GiB)))
    checks = {c.name: c for c in doctor_mod.run_doctor(cfg)}
    assert checks["disk_free"].status == status
    assert all(c.status != "fail" for c in checks.values() if c.name == "disk_free")


def test_ensure_free_space_keeps_a_headroom(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    head = fsutil.WRITE_HEADROOM_BYTES
    monkeypatch.setattr(fsutil.shutil, "disk_usage", _fake(head + 1000))
    assert fsutil.ensure_free_space(tmp_path / "not" / "yet", 1000) == head + 1000
    with pytest.raises(InsufficientDiskError) as exc:
        fsutil.ensure_free_space(tmp_path, 1001)
    assert exc.value.details["needed_bytes"] == 1001 and exc.value.code == "insufficient_disk"


@pytest.fixture(scope="module")
def base(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("disk") / "base"
    sc.prepare_base(root)
    return root


def test_ingest_refuses_before_writing_when_disk_is_low(
    base: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "ws"
    shutil.copytree(base, root)
    p = sc.open_platform(root)
    head = p.snapshots.head(source_schema().source_id)
    monkeypatch.setattr(fsutil.shutil, "disk_usage", _fake(100 * 2**20))
    with pytest.raises(InsufficientDiskError):
        sc.run_step(p, "ingest")
    monkeypatch.undo()
    assert p.snapshots.head(source_schema().source_id) == head
    assert p.snapshots.reconcile(dry_run=True) == {"staging": [], "orphan_segments": []}
    sc.run_step(p, "ingest", retry=True)  # space freed: the same command succeeds
    assert p.snapshots.head(source_schema().source_id) != head


def test_backfill_chunk_fails_typed_and_resumes_after_space_is_freed(
    base: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "ws"
    shutil.copytree(base, root)
    p = sc.open_platform(root)
    for step in ("ingest", "materialize", "refresh"):
        sc.run_step(p, step)
    monkeypatch.setattr(fsutil.shutil, "disk_usage", _fake(100 * 2**20))
    rep = sc.run_step(p, "backfill")
    monkeypatch.undo()
    by = {t.task: t for t in rep.tasks}
    assert rep.status == "failed" and by["chunk_0000"].status == "failed"
    assert str(by["chunk_0000"].error).startswith("insufficient_disk")
    assert not list(p.ws.backfills_dir.rglob("*.parquet"))
    done = PipelineRunner(p).run(sc.backfill_spec(p))
    assert done.status == "succeeded"
