from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any

import pyarrow.compute as pc
import pytest

from featureops.demo.generator import ScenarioConfig, generate
from featureops.errors import IntegrityError, InvalidInputError
from featureops.platform import Platform
from featureops.training.dataset import build_training_dataset, load_dataset
from featureops.training.model import (
    create_bundle,
    feature_matrix,
    load_bundle_model,
    train_models,
)
from featureops.training.negative_controls import label_window_features, latest_values_features
from tests.conftest import ingest_until, make_platform

FSV = "customer_activity@v1"
CFG = ScenarioConfig(n_customers=220, days=30, obs_start_day=7, obs_fraction=0.5)


@pytest.fixture(scope="module")
def trained(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    data = generate(CFG)
    p = make_platform(tmp_path_factory.mktemp("train") / "ws")
    repo = p.repo()
    fs = repo.feature_sets[FSV]
    reg = p.features.register(fs, repo.source_for(fs))
    end = CFG.start_dt + dt.timedelta(days=CFG.days)
    snap = ingest_until(p, data, end + dt.timedelta(days=2))
    assert snap is not None
    cutoff = end - dt.timedelta(days=1)
    ds = build_training_dataset(
        p.ws, p.registry, p.retriever, data.observations, reg, snap, cutoff, seed=3
    )
    run = train_models(p.ws, p.registry, ds, seed=3)
    return {"p": p, "data": data, "reg": reg, "snap": snap, "cutoff": cutoff, "ds": ds, "run": run}


def test_dataset_label_eligibility_splits_and_audit(trained: dict[str, Any]) -> None:
    ds, cutoff = trained["ds"], trained["cutoff"]
    m = ds.manifest
    assert m["audit"]["passed"], m["audit"]
    assert m["audit"]["oracle_recheck"]["checked_rows"] == 200
    assert m["excluded_label_unavailable"] > 0  # labels maturing after the cutoff are dropped
    assert pc.max(ds.table.column("label_available_at")).as_py() <= cutoff
    tr, va, te = (ds.split(s) for s in ("train", "validation", "test"))
    assert (
        pc.max(tr.column("prediction_time")).as_py() < pc.min(va.column("prediction_time")).as_py()
    )
    gap = (
        pc.min(va.column("prediction_time")).as_py() - pc.max(tr.column("prediction_time")).as_py()
    )
    assert gap >= dt.timedelta(hours=48)
    assert (
        pc.max(va.column("prediction_time")).as_py() < pc.min(te.column("prediction_time")).as_py()
    )
    assert m["embargoed_rows"] > 0
    assert "label" not in m["features"] and all("label" not in f["name"] for f in m["features"])


def test_dataset_is_content_addressed_and_checksummed(trained: dict[str, Any]) -> None:
    p: Platform = trained["p"]
    again = build_training_dataset(
        p.ws,
        p.registry,
        p.retriever,
        trained["data"].observations,
        trained["reg"],
        trained["snap"],
        trained["cutoff"],
        seed=3,
    )
    assert again.dataset_id == trained["ds"].dataset_id
    loaded = load_dataset(p.ws, p.registry, again.dataset_id)
    assert loaded.table.num_rows == trained["ds"].table.num_rows


@pytest.mark.parametrize("control", ["latest_values", "label_window"])
def test_negative_controls_fail_audit_and_cannot_train_by_default(
    trained: dict[str, Any], control: str
) -> None:
    p: Platform = trained["p"]
    spine = trained["data"].observations.drop_columns(["label", "label_available_at"])
    if control == "latest_values":
        feats = latest_values_features(
            p.retriever, spine, trained["reg"], trained["snap"], trained["cutoff"]
        )
    else:
        feats = label_window_features(
            p.retriever, spine, trained["reg"], trained["snap"], dt.timedelta(hours=24)
        )
    leaky = build_training_dataset(
        p.ws,
        p.registry,
        p.retriever,
        trained["data"].observations,
        trained["reg"],
        trained["snap"],
        trained["cutoff"],
        seed=3,
        kind=f"negative_control_{control}",
        features_override=feats,
    )
    audit = leaky.manifest["audit"]
    assert not audit["passed"]
    assert audit["provenance"]["feature_sets"]["customer_activity"]["rows_with_future_events"] > 0
    assert not audit["oracle_recheck"]["passed"]
    with pytest.raises(InvalidInputError):
        train_models(p.ws, p.registry, leaky, seed=3)


def test_training_run_selection_and_reproducibility(trained: dict[str, Any]) -> None:
    p: Platform = trained["p"]
    run = trained["run"].manifest
    assert run["selected_model"] != "dummy_prior"
    val = run["candidates_validation"]
    assert (
        val[run["selected_model"]]["validation"]["pr_auc"]
        > val["dummy_prior"]["validation"]["pr_auc"]
    )
    assert run["test"]["n"] == trained["ds"].manifest["splits"]["test"]["rows"]
    again = train_models(p.ws, p.registry, trained["ds"], seed=3)
    assert again.run_id == trained["run"].run_id  # same inputs -> same immutable run
    assert again.manifest["model_sha256"] == run["model_sha256"]
    other_seed = train_models(p.ws, p.registry, trained["ds"], seed=4)
    assert other_seed.run_id != trained["run"].run_id
    # retraining from scratch reproduces metrics within floating tolerance
    assert other_seed.manifest["candidates_validation"]["logreg_a1"]["validation"][
        "roc_auc"
    ] == pytest.approx(val["logreg_a1"]["validation"]["roc_auc"], rel=1e-6)


def test_bundle_integrity_and_prediction_equivalence(
    trained: dict[str, Any], tmp_path: Path
) -> None:
    p: Platform = trained["p"]
    bundle = create_bundle(p.ws, p.registry, trained["run"].run_id)
    assert p.registry.get_status("bundle", bundle["bundle_id"]) == "candidate"
    assert (p.ws.artifacts_dir / "bundles" / bundle["bundle_id"] / "MODEL_CARD.md").is_file()
    model = load_bundle_model(p.ws, bundle)
    rows = trained["ds"].split("test").slice(0, 25).to_pylist()
    direct = load_bundle_model(p.ws, bundle).predict_proba(
        feature_matrix(rows, bundle["features"])
    )[:, 1]
    again = model.predict_proba(feature_matrix(rows, bundle["features"]))[:, 1]
    assert list(direct) == list(again)
    tampered = dict(bundle, model_sha256="0" * 64)
    with pytest.raises(IntegrityError):
        load_bundle_model(p.ws, tampered)
    outside = dict(bundle, model_path="datasets/../../x.joblib")
    with pytest.raises(Exception):
        load_bundle_model(p.ws, outside)
