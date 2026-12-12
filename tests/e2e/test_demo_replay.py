"""End-to-end: the full P0 demo twice in fresh workspaces yields identical IDs.

Replay "b" runs in a separate Python process, so equality of dataset bytes,
prediction digests and model checksums is a cross-process statement.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from featureops.config import default_config
from featureops.demo.generator import DriftConfig, ScenarioConfig
from featureops.demo.run import MARKER, run_demo
from featureops.errors import ConflictError, InvalidInputError
from featureops.platform import Platform
from featureops.serving.predictor import PredictionService
from featureops.timeutil import FixedClock, parse_utc

REPO = Path(__file__).resolve().parents[2]
SMALL = ScenarioConfig(n_customers=250, days=56, drift=DriftConfig(start_day=49))

_CHILD = """
import json, sys
from pathlib import Path
from featureops.config import default_config
from featureops.demo.generator import DriftConfig, ScenarioConfig
from featureops.demo.run import run_demo
sc = ScenarioConfig(n_customers=250, days=56, drift=DriftConfig(start_day=49))
s = run_demo(default_config(Path(sys.argv[1]), Path(sys.argv[2])), scenario=sc, log=lambda _: None)
s.pop("_platform")
print(json.dumps(s, default=str))
"""


def _run_in_subprocess(root: Path) -> dict[str, object]:
    env = {**os.environ, "PYTHONPATH": str(REPO / "src")}
    out = subprocess.run(
        [sys.executable, "-c", _CHILD, str(root), str(REPO / "feature_repo")],
        check=True,
        capture_output=True,
        text=True,
        env=env,
        timeout=600,
    )
    return dict(json.loads(out.stdout.strip().splitlines()[-1]))


@pytest.mark.e2e
def test_demo_end_to_end_and_replay(tmp_path: Path) -> None:
    cfg = default_config(tmp_path / "a", REPO / "feature_repo")
    a = run_demo(cfg, scenario=SMALL, log=lambda _: None)
    a.pop("_platform")
    # the clock the demo prints for `featureops serve --clock-at` must actually serve
    clock = FixedClock(parse_utc(str(a["serve_clock_at"]), field="serve_clock_at"))
    served = PredictionService(Platform(cfg, clock=clock)).predict([["c00001"]])
    assert served.bundle_id == a["model_b1"]["bundle_id"]
    b: dict[str, object] = _run_in_subprocess(tmp_path / "b")
    assert a["dataset"]["audit"]["passed"]
    assert all(not c["audit_passed"] for c in a["negative_controls"].values())
    assert a["parity_g1"]["passed"] and a["parity_g1"]["mismatches"] == 0
    assert a["gates_b1"]["passed"]
    assert a["online_rollback_drill"]["prediction_after_rollback_to_g1"] == "stale_feature"
    assert a["model_rollback"]["served_after_rollback"] == a["model_b1"]["bundle_id"]
    assert not a["lineage_b1"]["problems"]
    mon = a["monitoring"]
    assert mon["control_g1"]["status"] != "alert"  # no-shift control
    assert mon["refresh_run"]["status"] == "succeeded"
    assert mon["drift_report"]["status"] == "alert"
    # 250 customers: max_cart_value_7d has <200 non-null values, so its PSI is reported as
    # insufficient_data by design; the channel-mix shift is the robust signal here
    assert "drift/tvd/last_channel" in mon["drift_report"]["alerts"]
    assert mon["train_split_warmup_truncated_fraction"] == 1.0
    for key in ("snapshot_t0",):
        assert a[key] == b[key]
    assert a["dataset"]["id"] == b["dataset"]["id"]
    assert a["model_b1"]["run_id"] == b["model_b1"]["run_id"]
    assert a["model_b1"]["bundle_id"] == b["model_b1"]["bundle_id"]
    assert a["generation_g1"]["generation_id"] == b["generation_g1"]["generation_id"]
    assert a["generation_g2"]["generation_id"] == b["generation_g2"]["generation_id"]
    assert a["model_b2"]["bundle_id"] == b["model_b2"]["bundle_id"]  # type: ignore[index]
    # bitwise reproducible: identical selection and identical metrics, no tolerance
    assert a["model_b1"] == b["model_b1"]
    for name in ("a", "b"):
        ds = tmp_path / name / "datasets" / str(a["dataset"]["id"]) / "manifest.json"
        assert ds.is_file()
    sha = [
        json.loads(
            (tmp_path / n / "datasets" / str(a["dataset"]["id"]) / "manifest.json").read_text(
                encoding="utf-8"
            )
        )["sha256"]
        for n in ("a", "b")
    ]
    assert sha[0] == sha[1]


@pytest.mark.e2e
def test_demo_rerun_without_reset_fails_fast(tmp_path: Path) -> None:
    cfg = default_config(tmp_path / "ws", REPO / "feature_repo")
    small = ScenarioConfig(n_customers=60, days=56, drift=DriftConfig(start_day=49))
    run_demo(cfg, scenario=small, log=lambda _: None)
    with pytest.raises(ConflictError):
        run_demo(cfg, scenario=small, log=lambda _: None)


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
