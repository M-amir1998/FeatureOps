"""End-to-end: the full P0 demo twice in fresh workspaces yields identical IDs."""

from __future__ import annotations

from pathlib import Path

import pytest

from featureops.config import default_config
from featureops.demo.generator import DriftConfig, ScenarioConfig
from featureops.demo.run import MARKER, run_demo
from featureops.errors import InvalidInputError

REPO = Path(__file__).resolve().parents[2]
SMALL = ScenarioConfig(n_customers=250, days=56, drift=DriftConfig(start_day=49))


@pytest.mark.e2e
def test_demo_end_to_end_and_replay(tmp_path: Path) -> None:
    runs = []
    for name in ("a", "b"):
        cfg = default_config(tmp_path / name, REPO / "feature_repo")
        s = run_demo(cfg, scenario=SMALL, log=lambda _: None)
        s.pop("_platform")
        runs.append(s)
    a, b = runs
    assert a["dataset"]["audit"]["passed"]
    assert all(not c["audit_passed"] for c in a["negative_controls"].values())
    assert a["parity_g1"]["passed"] and a["parity_g1"]["mismatches"] == 0
    assert a["gates_b1"]["passed"]
    assert a["online_rollback_drill"]["prediction_after_rollback_to_g1"] == "stale_feature"
    assert a["model_rollback"]["served_after_rollback"] == a["model_b1"]["bundle_id"]
    assert not a["lineage_b1"]["problems"]
    for key in ("snapshot_t0",):
        assert a[key] == b[key]
    assert a["dataset"]["id"] == b["dataset"]["id"]
    assert a["model_b1"]["run_id"] == b["model_b1"]["run_id"]
    assert a["model_b1"]["bundle_id"] == b["model_b1"]["bundle_id"]
    assert a["generation_g1"]["generation_id"] == b["generation_g1"]["generation_id"]
    assert a["generation_g2"]["generation_id"] == b["generation_g2"]["generation_id"]
    # model bytes are not bitwise reproducible across processes; metrics agree closely
    for metric in ("roc_auc", "pr_auc", "brier"):
        assert a["model_b1"]["test"][metric] == pytest.approx(
            b["model_b1"]["test"][metric], abs=1e-3
        )


@pytest.mark.e2e
def test_demo_refuses_foreign_workspace(tmp_path: Path) -> None:
    root = tmp_path / "foreign"
    root.mkdir()
    (root / "important.txt").write_text("user data")
    with pytest.raises(InvalidInputError):
        run_demo(
            default_config(root, REPO / "feature_repo"),
            scenario=SMALL,
            reset=True,
            log=lambda _: None,
        )
    assert (root / "important.txt").exists() and not (root / MARKER).exists()
