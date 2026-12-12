"""Local CI and Jenkins stay in step; deployment files keep their safety settings."""

from __future__ import annotations

import copy
import importlib.util
import re
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml

from featureops.config import load_config

ROOT = Path(__file__).resolve().parents[2]


def _load_ci() -> ModuleType:
    spec = importlib.util.spec_from_file_location("featureops_ci_script", ROOT / "scripts/ci.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve annotations via sys.modules
    spec.loader.exec_module(module)
    return module


ci = _load_ci()
JENKINSFILE = (ROOT / "Jenkinsfile").read_text(encoding="utf-8")


def test_every_jenkins_stage_runs_a_local_ci_stage_and_vice_versa() -> None:
    called = re.findall(r"\bci\('([a-z-]+)'\)", JENKINSFILE)
    assert called, "Jenkinsfile calls no ci() stages"
    assert len(called) == len(set(called))
    assert set(called) == set(ci.STAGES)
    required = [name for name, stage in ci.STAGES.items() if stage.required]
    assert called[: len(required)] == required  # same order as local CI


def test_jenkins_parameters_default_to_false_and_credentials_skip_prs() -> None:
    for name in ("RUN_SERVICE_TESTS", "RUN_AIRFLOW_TESTS", "RUN_BENCHMARKS", "BUILD_IMAGE"):
        assert re.search(rf"booleanParam\(name: '{name}', defaultValue: false", JENKINSFILE)
    assert "booleanParam(name: 'RENDER_DOCS', defaultValue: false" in JENKINSFILE
    assert "disableConcurrentBuilds()" in JENKINSFILE
    assert "timeout(time:" in JENKINSFILE
    # the only credential is bound in a stage that never runs for change requests
    assert JENKINSFILE.count("withCredentials") == 1
    image_stage = JENKINSFILE[JENKINSFILE.index("stage('Docker image')") :]
    assert image_stage.index("not { changeRequest() }") < image_stage.index("withCredentials")


def test_no_github_actions_workflows() -> None:
    assert not (ROOT / ".github" / "workflows").exists()


def _good_summary() -> dict[str, Any]:
    return {
        "synthetic_data": True,
        "dataset": {"audit": {"passed": True, "oracle_recheck": {"mismatches": 0}}},
        "negative_controls": {
            "latest_values_join": {"audit_passed": False},
            "label_window_join": {"audit_passed": False},
        },
        "parity_g1": {"passed": True, "mismatches": 0},
        "gates_b1": {"passed": True},
        "model_rollback": {
            "active_after_rollback": "bnd_1",
            "served_after_rollback": "bnd_1",
            "served_after_promote": "bnd_2",
        },
        "online_rollback_drill": {"prediction_after_rollback_to_g1": "stale_features"},
        "lineage_b1": {"problems": []},
        "monitoring": {"control_g1": {"status": "ok"}, "drift_report": {"status": "alert"}},
    }


def test_demo_gates_accept_a_good_summary() -> None:
    assert ci.check_demo_gates(_good_summary()) == []


@pytest.mark.parametrize(
    ("path", "value", "fragment"),
    [
        (("synthetic_data",), False, "synthetic"),
        (("dataset", "audit", "passed"), False, "leakage audit"),
        (("dataset", "audit", "oracle_recheck", "mismatches"), 2, "oracle"),
        (("negative_controls", "latest_values_join", "audit_passed"), True, "leaky control"),
        (("parity_g1", "mismatches"), 1, "parity"),
        (("gates_b1", "passed"), False, "release gates"),
        (("model_rollback", "served_after_rollback"), "bnd_2", "rollback"),
        (("online_rollback_drill", "prediction_after_rollback_to_g1"), "served", "TTL"),
        (("lineage_b1", "problems"), ["missing node"], "lineage"),
        (("monitoring", "control_g1", "status"), "alert", "no-shift"),
        (("monitoring", "drift_report", "status"), "ok", "injected drift"),
    ],
)
def test_demo_gates_report_each_violation(path: tuple[str, ...], value: Any, fragment: str) -> None:
    summary = copy.deepcopy(_good_summary())
    node = summary
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    failures = ci.check_demo_gates(summary)
    assert len(failures) == 1
    assert fragment in failures[0]


def test_demo_gates_fail_closed_on_missing_sections() -> None:
    assert len(ci.check_demo_gates({})) >= 8


def test_configs_validate() -> None:
    assert load_config(ROOT / "configs/ci.yaml").root.name == "ci-demo"
    docker = load_config(ROOT / "configs/docker.yaml")
    assert docker.serving.auth_token_env == "FEATUREOPS_API_TOKEN"


def test_compose_binds_loopback_only_and_hardens_services() -> None:
    compose = yaml.safe_load((ROOT / "compose.yaml").read_text(encoding="utf-8"))
    for name, service in compose["services"].items():
        assert service.get("profiles"), f"{name} must sit behind a profile"
        assert service.get("read_only") is True
        assert "ALL" in service.get("cap_drop", [])
        assert service.get("mem_limit") and service.get("cpus")
        for port in service.get("ports", []):
            assert str(port).startswith("127.0.0.1:"), f"{name} publishes {port} beyond loopback"
    assert ":?" in compose["services"]["api"]["environment"]["FEATUREOPS_API_TOKEN"]


def test_dockerfile_runs_unprivileged_without_baked_data() -> None:
    text = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    users = re.findall(r"^USER\s+(\S+)", text, flags=re.M)
    assert users and users[-1] not in ("root", "0")
    assert "HEALTHCHECK" in text
    assert not re.search(r"^COPY\s+\.\s", text, flags=re.M), "never copy the whole context"
    assert "uv sync --frozen" in text
    ignored = (ROOT / ".dockerignore").read_text(encoding="utf-8").split()
    for entry in (".featureops", ".env", "results", "**/*.parquet", "**/*.db"):
        assert entry in ignored
