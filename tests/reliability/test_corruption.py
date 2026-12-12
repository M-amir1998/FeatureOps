"""Corrupted-artifact detection, scan (``featureops verify``) and consumers.

Every case flips one byte in place (same length), so detection relies on
hashing, not on a size check. Each case runs on its own copy of a workspace
built once per module.
"""

from __future__ import annotations

import datetime as dt
import shutil
import sqlite3
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

from featureops.cli.main import _register_subcommands, app
from featureops.demo.generator import ScenarioConfig, generate, source_schema
from featureops.errors import IntegrityError
from featureops.hashing import file_sha256
from featureops.integrity import verify_workspace
from featureops.pipelines.backfill import backfill_params, build_backfill
from featureops.pipelines.definitions import (
    build_refresh,
    build_train,
    refresh_params,
    train_params,
)
from featureops.pipelines.runner import PipelineRunner
from featureops.platform import Platform
from featureops.timeutil import FixedClock
from featureops.training import model as model_mod
from featureops.training.dataset import load_dataset
from featureops.training.model import create_bundle, load_bundle_model
from tests.conftest import ingest_until, make_platform

FSV = "customer_activity@v1"
REPO = Path(__file__).resolve().parents[2]
SC = ScenarioConfig(n_customers=220, days=30, obs_start_day=7, obs_fraction=0.5)
END = SC.start_dt + dt.timedelta(days=SC.days)


def _open(root: Path) -> Platform:
    return make_platform(root, FixedClock(END + dt.timedelta(days=2, hours=1)))


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    base = tmp_path_factory.mktemp("corrupt")
    root = base / "ws"
    data = generate(SC)
    p = _open(root)
    repo = p.repo()
    p.features.register(repo.feature_sets[FSV], repo.source_for(repo.feature_sets[FSV]))
    assert isinstance(p.clock, FixedClock)
    ingest_until(p, data, END + dt.timedelta(days=1))
    p.clock.set(END + dt.timedelta(days=2, hours=1))
    p.materializer.materialize(FSV)
    obs = base / "obs.parquet"
    pq.write_table(data.observations, obs)
    train = PipelineRunner(p).run(
        build_train(train_params(p, FSV, obs, END - dt.timedelta(days=1), seed=3))
    )
    assert train.status == "succeeded", train.to_dict()
    bparams = backfill_params(
        p, FSV, END - dt.timedelta(days=4), END - dt.timedelta(days=1), step="1d", chunk_points=2
    )
    bf = PipelineRunner(p).run(build_backfill(bparams))
    assert bf.status == "succeeded"
    return {
        "root": root,
        "obs": obs,
        "train_run": train.run_id,
        "train_params": train.params,
        "dataset_id": train.output("build_dataset")["dataset_id"],
        "run_id": train.output("train")["run_id"],
        "bundle_id": train.output("bundle")["bundle_id"],
        "backfill_run": bf.run_id,
        "backfill_params": bparams,
        "backfill_id": bf.output("finalize")["backfill_id"],
    }


@pytest.fixture
def ws(built: dict[str, Any], tmp_path: Path) -> Platform:
    root = tmp_path / "ws"
    shutil.copytree(built["root"], root)
    return _open(root)


def flip(path: Path) -> None:
    raw = bytearray(path.read_bytes())
    i = len(raw) // 2
    raw[i] ^= 0xFF
    path.write_bytes(bytes(raw))


def problems(p: Platform) -> list[tuple[str, str]]:
    return [(x["kind"], x["problem"]) for x in verify_workspace(p).problems]


def test_clean_workspace_verifies_every_artifact_kind(ws: Platform) -> None:
    rep = verify_workspace(ws)
    assert rep.ok, rep.problems
    for kind in (
        "registry",
        "online_store",
        "snapshot",
        "snapshot_file",
        "dataset",
        "training_run",
        "bundle",
        "backfill_chunk",
        "generation",
    ):
        assert rep.checked.get(kind, 0) >= 1, (kind, rep.checked)


def test_snapshot_file_corruption_blocks_the_refresh_pipeline(ws: Platform) -> None:
    head = ws.snapshots.get_snapshot(str(ws.snapshots.head(source_schema().source_id)))
    flip(ws.ws.resolve(head.files[0].path))
    assert ("snapshot_file", "checksum mismatch") in problems(ws)
    before = ws.online.current(FSV)
    assert isinstance(ws.clock, FixedClock)
    ws.clock.advance(dt.timedelta(hours=1))
    rep = PipelineRunner(ws).run(build_refresh(refresh_params(ws, FSV)))
    by = {t.task: t for t in rep.tasks}
    assert rep.status == "failed"
    assert by["verify_snapshot"].status == "failed"
    assert "integrity_error" in str(by["verify_snapshot"].error)
    assert by["materialize"].status == "upstream_failed"
    after = ws.online.current(FSV)
    assert before is not None and after is not None
    assert after.generation_id == before.generation_id


def test_dataset_corruption_fails_closed(ws: Platform, built: dict[str, Any]) -> None:
    ds = ws.registry.get_object("dataset", built["dataset_id"])
    flip(ws.ws.resolve(ds.manifest["path"]))
    assert problems(ws) == [("dataset", "checksum mismatch")]
    with pytest.raises(IntegrityError):
        load_dataset(ws.ws, ws.registry, built["dataset_id"])
    # resubmitting the succeeded train run notices the damage, but an immutable
    # dataset is never rewritten in place: the repair attempt fails closed
    rep = PipelineRunner(ws).run(build_train(built["train_params"]))
    by = {t.task: t for t in rep.tasks}
    assert rep.status == "failed" and by["build_dataset"].status == "failed"
    assert "integrity_error" in str(by["build_dataset"].error)
    assert [e["detail"]["tasks"] for e in ws.registry.audit_log(kind="pipeline.repair")]


def test_training_run_model_corruption_blocks_bundling(ws: Platform, built: dict[str, Any]) -> None:
    run = ws.registry.get_object("training_run", built["run_id"])
    flip(ws.ws.resolve(run.manifest["model_path"]))
    assert ("training_run", "checksum mismatch") in problems(ws)
    with pytest.raises(IntegrityError):
        create_bundle(ws.ws, ws.registry, built["run_id"], missing_entity_policy="reject")


def test_bundle_model_corruption_is_refused_before_unpickling(
    ws: Platform, built: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle = ws.registry.get_object("bundle", built["bundle_id"])
    flip(ws.ws.resolve(bundle.manifest["model_path"]))
    assert problems(ws) == [("bundle", "checksum mismatch")]

    def never(*_a: object, **_k: object) -> object:
        raise AssertionError("joblib.load must not run on an unverified file")

    monkeypatch.setattr(model_mod.joblib, "load", never)
    with pytest.raises(IntegrityError, match="checksum"):
        load_bundle_model(ws.ws, bundle.manifest)


def test_backfill_chunk_corruption_is_repaired_by_resubmission(
    ws: Platform, built: dict[str, Any]
) -> None:
    bf = ws.registry.get_object("backfill", built["backfill_id"])
    chunk = bf.manifest["chunks"][0]
    path = ws.ws.resolve(chunk["path"])
    flip(path)
    assert problems(ws) == [("backfill_chunk", "checksum mismatch")]
    rep = PipelineRunner(ws).run(build_backfill(built["backfill_params"]))
    assert rep.status == "succeeded"
    assert file_sha256(path) == chunk["sha256"]  # recomputed bit-identically
    assert verify_workspace(ws).ok
    repairs = ws.registry.audit_log(kind="pipeline.repair")
    assert [e["detail"]["tasks"] for e in repairs] == [["chunk_0000"]]
    # an intact succeeded run is still answered without executing anything
    assert PipelineRunner(ws).run(build_backfill(built["backfill_params"])).status == (
        "already_succeeded"
    )


def test_online_row_tampering_is_detected(ws: Platform) -> None:
    gen = ws.online.current(FSV)
    assert gen is not None
    conn = sqlite3.connect(ws.ws.online_path)
    try:
        with conn:
            conn.execute(
                "UPDATE feature_rows SET payload = payload || ' ' WHERE generation_id=? AND "
                "entity_key=(SELECT min(entity_key) FROM feature_rows WHERE generation_id=?)",
                (gen.generation_id, gen.generation_id),
            )
    finally:
        conn.close()
    assert problems(ws) == [("generation", "stored rows do not match checksum")]


def test_unreadable_registry_is_reported_by_the_cli(ws: Platform, tmp_path: Path) -> None:
    reg = ws.ws.registry_path
    raw = bytearray(reg.read_bytes())
    raw[:16] = b"\x00" * 16  # destroy the SQLite header
    reg.write_bytes(bytes(raw))
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        f"root: ws\nfeature_repo: {(REPO / 'feature_repo').as_posix()}\n", encoding="utf-8"
    )
    _register_subcommands()
    res = CliRunner().invoke(app, ["verify", "--config", str(cfg), "--json"])
    assert res.exit_code == IntegrityError.exit_code, res.output
    assert '"kind": "registry"' in res.output and "unreadable" in res.output
    assert str(tmp_path) not in res.output
