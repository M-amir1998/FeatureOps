from __future__ import annotations

import datetime as dt
import threading
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from featureops.config import default_config
from featureops.demo.generator import DriftConfig, ScenarioConfig
from featureops.demo.run import run_demo
from featureops.errors import GateFailedError, NotFoundError
from featureops.platform import Platform
from featureops.serving.app import create_app
from featureops.serving.predictor import PredictionService
from featureops.serving.release import ReleaseManager
from featureops.timeutil import FixedClock
from featureops.training.model import create_bundle, feature_matrix, load_bundle_model

REPO = Path(__file__).resolve().parents[2]
SMALL = ScenarioConfig(n_customers=300, days=56, drift=DriftConfig(start_day=49))


@pytest.fixture(scope="module")
def demo(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    root = tmp_path_factory.mktemp("demo") / "ws"
    cfg = default_config(root, REPO / "feature_repo")
    summary = run_demo(cfg, scenario=SMALL, log=lambda s: None)
    return summary


def _client(p: Platform, token: str | None = None) -> TestClient:
    return TestClient(create_app(p, auth_token=token))


def test_health_ready_model_and_feature_sets(demo: dict[str, Any]) -> None:
    p: Platform = demo["_platform"]
    c = _client(p)
    assert c.get("/healthz").json() == {"status": "ok"}
    ready = c.get("/readyz")
    assert ready.status_code == 200 and ready.json()["ready"]
    model = c.get("/v1/model").json()
    assert model["bundle_id"] == demo["model_b1"]["bundle_id"]
    assert model["synthetic_data"] is True
    fsets = c.get("/v1/feature-sets").json()["feature_sets"]
    assert [f["version_id"] for f in fsets] == ["customer_activity@v1"]


def test_predict_matches_direct_frozen_model_call(demo: dict[str, Any]) -> None:
    p: Platform = demo["_platform"]
    c = _client(p)
    resp = c.post(
        "/v1/predict",
        json={"entities": [{"key": ["c00001"]}, {"key": ["c00042"]}, {"key": ["nobody"]}]},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    # the demo ends with the week-3 refresh pipeline: G3 is the current generation
    assert body["generation_id"] == demo["monitoring"]["generation_g3"]["generation_id"]
    assert body["predictions"][2]["reason_codes"] == ["missing_entity_empty_history"]
    rm = ReleaseManager(p)
    manifest = rm.bundle(body["bundle_id"])
    gen = p.online.get_generation(body["generation_id"])
    keys = [pr["entity_key"] for pr in body["predictions"]]
    read = p.online.get_features(keys, manifest["feature_set"], gen.generation_id)
    empty = dict(zip(gen.feature_names, gen.manifest["empty_history_values"], strict=True))
    rows = [r.values if r.status == "ok" else empty for r in read.records]
    direct = load_bundle_model(p.ws, manifest).predict_proba(
        feature_matrix(rows, manifest["features"])
    )[:, 1]
    assert [pr["probability"] for pr in body["predictions"]] == [float(x) for x in direct]


def test_feature_retrieval_and_errors(demo: dict[str, Any]) -> None:
    p: Platform = demo["_platform"]
    c = _client(p)
    ok = c.post(
        "/v1/features:retrieve",
        json={"feature_set_version": "customer_activity@v1", "entities": [{"key": ["c00001"]}]},
    )
    assert ok.status_code == 200 and ok.json()["records"][0]["status"] == "ok"
    wrong_gen = c.post(
        "/v1/features:retrieve",
        json={
            "feature_set_version": "customer_activity@v1",
            "entities": [{"key": ["c00001"]}],
            "generation_id": "gen_0000000000000000",
        },
    )
    assert wrong_gen.status_code == 404
    unknown_fs = c.post(
        "/v1/features:retrieve",
        json={"feature_set_version": "nope@v9", "entities": [{"key": ["c00001"]}]},
    )
    assert unknown_fs.status_code == 404
    bad = c.post("/v1/predict", json={"entities": [], "extra": 1})
    assert bad.status_code == 422
    huge = c.post(
        "/v1/predict",
        content=b"{" + b" " * 70_000 + b"}",
        headers={"content-type": "application/json"},
    )
    assert huge.status_code == 413
    too_many = c.post("/v1/predict", json={"entities": [{"key": ["c1"]}] * 501})
    assert too_many.status_code == 422


def test_time_travel_and_staleness_are_rejected(demo: dict[str, Any]) -> None:
    p: Platform = demo["_platform"]
    c = _client(p)
    current = demo["monitoring"]["generation_g3"]
    gen_asof = dt.datetime.fromisoformat(current["as_of"].replace("Z", "+00:00"))
    early = (gen_asof - dt.timedelta(hours=1)).isoformat()
    assert (
        c.post(
            "/v1/predict", json={"entities": [{"key": ["c00001"]}], "request_time": early}
        ).status_code
        == 422
    )
    late = (gen_asof + dt.timedelta(hours=40)).isoformat()
    stale = c.post("/v1/predict", json={"entities": [{"key": ["c00001"]}], "request_time": late})
    assert stale.status_code == 409 and stale.json()["error"] == "stale_feature"


def test_auth_and_metrics(demo: dict[str, Any]) -> None:
    p: Platform = demo["_platform"]
    c = _client(p, token="s3cret-token-for-tests")
    assert c.post("/v1/predict", json={"entities": [{"key": ["c00001"]}]}).status_code == 401
    assert c.get("/v1/model", headers={"Authorization": "Bearer wrong"}).status_code == 401
    good = {"Authorization": "Bearer s3cret-token-for-tests"}
    assert (
        c.post("/v1/predict", json={"entities": [{"key": ["c00001"]}]}, headers=good).status_code
        == 200
    )
    text = c.get("/metrics", headers=good).text
    assert "featureops_predictions_total" in text and "c00001" not in text
    assert "s3cret" not in text


def test_readiness_fails_without_deployment(tmp_path: Path) -> None:
    p = Platform(default_config(tmp_path / "empty", REPO / "feature_repo"))
    r = _client(p).get("/readyz")
    assert r.status_code == 503 and not r.json()["ready"]
    assert _client(p).post("/v1/predict", json={"entities": [{"key": ["x"]}]}).status_code == 404


def test_release_gates_refuse_leaky_and_unvalidated_bundles(demo: dict[str, Any]) -> None:
    p: Platform = demo["_platform"]
    rm = ReleaseManager(p)
    leaky_ds = demo["negative_controls"]["label_window_join"]["dataset_id"]
    leaky_run = next(
        o for o in p.registry.list_objects("training_run") if o.manifest["dataset_id"] == leaky_ds
    )
    leaky_bundle = create_bundle(p.ws, p.registry, leaky_run.id)
    with pytest.raises(GateFailedError):
        rm.promote(leaky_bundle["bundle_id"])
    report = rm.validate(leaky_bundle["bundle_id"])
    gates = {g.name: g.passed for g in report.gates}
    assert not report.passed and gates["leakage_audit"] is False
    assert gates["feature_compatibility"] and gates["offline_online_parity"]
    assert rm.status(leaky_bundle["bundle_id"]) == "candidate"


def test_corrupted_artifact_fails_integrity_gate(demo: dict[str, Any]) -> None:
    p: Platform = demo["_platform"]
    rm = ReleaseManager(p)
    run_id = demo["model_b1"]["run_id"]
    b = create_bundle(p.ws, p.registry, run_id, missing_entity_policy="reject")
    path = p.ws.resolve(b["model_path"])
    original = path.read_bytes()
    try:
        path.write_bytes(original[:-10] + b"0123456789")
        rep = rm.validate(b["bundle_id"])
        assert not rep.passed and not {g.name: g.passed for g in rep.gates}["artifact_integrity"]
    finally:
        path.write_bytes(original)


def test_concurrent_predictions_during_release(demo: dict[str, Any]) -> None:
    p: Platform = demo["_platform"]
    rm = ReleaseManager(p)
    b1, b2 = demo["model_b1"]["bundle_id"], demo["model_b2"]["bundle_id"]
    svc = PredictionService(p)
    seen: list[str] = []
    errors: list[BaseException] = []
    stop = threading.Event()

    def worker() -> None:
        try:
            while not stop.is_set():
                seen.append(svc.predict([["c00001"], ["c00002"]]).bundle_id)
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(3)]
    for t in threads:
        t.start()
    rm.promote(b2, reason="concurrency test")
    rm.rollback(reason="concurrency test")
    stop.set()
    for t in threads:
        t.join()
    assert not errors and set(seen) <= {b1, b2}
    assert rm.active() is not None and rm.active()["bundle_id"] == b1  # type: ignore[index]


def test_rollback_without_history_and_unknown_bundle(tmp_path: Path) -> None:
    p = Platform(
        default_config(tmp_path / "e", REPO / "feature_repo"),
        clock=FixedClock(dt.datetime(2026, 1, 1, tzinfo=dt.UTC)),
    )
    rm = ReleaseManager(p)
    with pytest.raises(NotFoundError):
        rm.rollback()
    with pytest.raises(NotFoundError):
        rm.promote("bnd_0000000000000000")
