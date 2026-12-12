"""Monitoring: statistics, frozen references, no-shift control, injected drift, freshness."""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pytest

from featureops.config import MonitoringSettings
from featureops.demo.generator import DriftConfig, ScenarioConfig, generate
from featureops.errors import NotFoundError
from featureops.monitoring.monitor import build_reference, run_monitor
from featureops.monitoring.profile import (
    bin_proportions,
    build_profile,
    compare_feature,
    js_divergence,
    psi,
    quantile_edges,
    tvd,
)
from featureops.pipelines.definitions import build_refresh, refresh_params
from featureops.pipelines.runner import PipelineRunner
from featureops.platform import Platform
from featureops.timeutil import FixedClock, parse_utc
from featureops.training.dataset import build_training_dataset
from tests.conftest import ingest_until, make_platform

FSV = "customer_activity@v1"


# ---------------------------------------------------------------- statistics
def test_psi_tvd_js_basic_properties() -> None:
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 20_000)
    edges = quantile_edges(ref, 10)
    e = bin_proportions(ref, edges)
    assert len(edges) == 9 and abs(sum(e) - 1) < 1e-9
    assert psi(e, e) == 0.0
    same = bin_proportions(rng.normal(0, 1, 20_000), edges)
    shifted = bin_proportions(rng.normal(0.8, 1, 20_000), edges)
    assert psi(e, same) < 0.01 < 0.25 < psi(e, shifted)
    empty_bin = [0.0, *e[1:-1], e[-1] + e[0]]
    assert np.isfinite(psi(e, empty_bin))  # epsilon floor keeps empty bins finite
    assert tvd({"a": 1.0}, {"b": 1.0}) == 1.0 and js_divergence({"a": 1.0}, {"b": 1.0}) == 1.0
    assert tvd({"a": 0.5, "b": 0.5}, {"a": 0.5, "b": 0.5}) == 0.0


def test_discrete_features_get_deduplicated_edges_and_unseen_categories() -> None:
    counts = np.array([0] * 700 + [1] * 200 + [2] * 80 + [5] * 20, dtype=float)
    assert quantile_edges(counts, 10) == [0.0, 1.0]  # observed values only, deduplicated
    t = pa.table({"n": pa.array(counts), "ch": pa.array(["web"] * 600 + ["app"] * 400)})
    prof = build_profile(t, [{"name": "n", "dtype": "int"}, {"name": "ch", "dtype": "string"}])
    assert prof["ch"]["categories"] == ["web", "app"]
    cur = compare_feature(prof["ch"], pa.array(["web"] * 500 + ["kiosk"] * 500))
    assert cur["proportions"]["__other__"] == 0.5 and cur["tvd"] == pytest.approx(0.5)
    with_nulls = compare_feature(prof["n"], pa.array([None] * 300 + [0.0] * 700))
    assert with_nulls["null_rate"] == 0.3 and with_nulls["n_non_null"] == 700


# ---------------------------------------------------------------- scenarios
@dataclass
class World:
    p: Platform
    ref_id: str
    train_ref: dict[str, Any]
    g1: str
    g3: str
    t0: dt.datetime
    t3: dt.datetime


def _world(root: Path, drift: bool) -> World:
    sc = ScenarioConfig(
        n_customers=400, days=56, drift=DriftConfig(start_day=49) if drift else None
    )
    data = generate(sc)
    clock = FixedClock(sc.start_dt)
    p = make_platform(root, clock)
    repo = p.repo()
    fs = repo.feature_sets[FSV]
    reg = p.features.register(fs, repo.source_for(fs))
    t0 = sc.start_dt + dt.timedelta(days=42, hours=6)
    snap0 = ingest_until(p, data, t0)
    assert snap0 is not None
    ds = build_training_dataset(
        p.ws, p.registry, p.retriever, data.observations, reg, snap0, t0, seed=1
    )
    ref = build_reference(p, ds.dataset_id, split="test")
    train_ref = build_reference(p, ds.dataset_id, split="train")
    g1 = p.materializer.materialize(FSV).generation_id
    t3 = sc.start_dt + dt.timedelta(days=56, hours=6)
    ingest_until(p, data, t3)
    g3 = p.materializer.materialize(FSV).generation_id
    return World(p, ref["reference_id"], train_ref, g1, g3, t0, t3)


@pytest.fixture(scope="module")
def drift_world(tmp_path_factory: pytest.TempPathFactory) -> World:
    return _world(tmp_path_factory.mktemp("drift"), drift=True)


@pytest.fixture(scope="module")
def calm_world(tmp_path_factory: pytest.TempPathFactory) -> World:
    return _world(tmp_path_factory.mktemp("calm"), drift=False)


def _alerts(rep: Any, category: str = "drift") -> set[tuple[str, str | None]]:
    return {
        (c.name, c.feature) for c in rep.checks if c.category == category and c.status == "alert"
    }


def test_no_shift_control_raises_no_drift_alerts(calm_world: World) -> None:
    w = calm_world
    for gen, at in ((w.g1, w.t0), (w.g3, w.t3)):
        rep = run_monitor(w.p, w.ref_id, generation_id=gen, now=at + dt.timedelta(hours=1))
        assert _alerts(rep) == set(), [(c.name, c.feature, c.value) for c in rep.alerts()]
        assert rep.status in ("ok", "warn")
        assert not _alerts(rep, "freshness") and not _alerts(rep, "source")


def test_injected_drift_alerts_on_the_shifted_features_only(drift_world: World) -> None:
    w = drift_world
    before = run_monitor(w.p, w.ref_id, generation_id=w.g1, now=w.t0 + dt.timedelta(hours=1))
    assert _alerts(before) == set()
    after = run_monitor(w.p, w.ref_id, generation_id=w.g3, now=w.t3 + dt.timedelta(hours=1))
    alerts = _alerts(after)
    assert ("tvd", "last_channel") in alerts  # channel mix shift toward app
    assert ("psi", "max_cart_value_7d") in alerts  # amount shift x1.6
    untouched = {"view_count_24h", "view_count_7d", "cart_count_7d", "purchase_count_7d"}
    assert not {f for _, f in alerts} & untouched
    assert after.status == "alert"


def test_train_split_reference_reports_warmup_truncation(drift_world: World) -> None:
    w = drift_world
    tr = w.train_ref
    assert tr["warmup"]["truncated_fraction"] == 1.0 and tr["warnings"]
    test_ref = w.p.registry.get_object("monitor_reference", w.ref_id).manifest
    assert test_ref["warmup"]["truncated_rows"] == 0 and not test_ref["warnings"]
    # frozen + immutable: rebuilding returns the identical stored object
    again = build_reference(w.p, tr["window"]["id"], split="train")
    assert again["reference_id"] == tr["reference_id"] and again["profile"] == tr["profile"]


def test_freshness_alerts_for_stale_generation_and_lagging_source(drift_world: World) -> None:
    w = drift_world
    # daily batches keep the source lag below 30h while they keep arriving
    on_time = run_monitor(w.p, w.ref_id, generation_id=w.g1, now=w.t0 + dt.timedelta(hours=60))
    fresh = {c.name: c for c in on_time.checks if c.category == "freshness"}
    assert fresh["source_watermark_lag_hours"].status == "ok"  # day-44 batch landed: 18h
    assert fresh["generation_age_hours"].status == "alert"  # but G1 is 66h old
    # 40h after the last batch (day 56 00:00 watermark + 6h + 40h): source lag 46h
    late = w.t3 + dt.timedelta(hours=40)
    rep = run_monitor(w.p, w.ref_id, generation_id=w.g3, now=late)
    by_name = {c.name: c for c in rep.checks if c.category == "freshness"}
    assert by_name["generation_age_hours"].status == "alert"
    assert by_name["source_watermark_lag_hours"].value == 46.0
    assert by_name["source_watermark_lag_hours"].status == "alert"
    assert by_name["watermark_violations"].status == "ok"


def test_small_samples_are_insufficient_not_ok(drift_world: World) -> None:
    w = drift_world
    strict = w.p.cfg.model_copy(update={"monitoring": MonitoringSettings(min_sample_size=10_000)})
    p2 = Platform(strict, clock=w.p.clock)
    rep = run_monitor(p2, w.ref_id, generation_id=w.g3, now=w.t3 + dt.timedelta(hours=1))
    drift = [c for c in rep.checks if c.category == "drift"]
    assert drift and all(c.status == "insufficient_data" for c in drift)
    assert rep.counts["insufficient_data"] >= len(drift)


def test_reports_are_persisted_static_and_registered(drift_world: World) -> None:
    w = drift_world
    rep = run_monitor(w.p, w.ref_id, generation_id=w.g3, now=w.t3 + dt.timedelta(hours=1))
    obj = w.p.registry.get_object("monitor_report", rep.report_id).manifest
    files = {k: w.p.ws.resolve(v) for k, v in obj["paths"].items()}
    assert all(f.is_file() for f in files.values())
    page = files["html"].read_text(encoding="utf-8")
    assert "<script" not in page and "http" not in page.replace("http-equiv", "")
    assert "max_cart_value_7d" in page and "alert" in page
    data = json.loads(files["json"].read_text(encoding="utf-8"))
    assert data["report_id"] == rep.report_id and data["synthetic_data"] is True
    assert "| drift | psi | max_cart_value_7d |" in files["md"].read_text(encoding="utf-8")
    with pytest.raises(NotFoundError):
        run_monitor(w.p, "ref_doesnotexist0000", generation_id=w.g3)


def test_refresh_pipeline_runs_monitor_task(tmp_path: Path) -> None:
    w = _world(tmp_path / "ws", drift=True)
    assert isinstance(w.p.clock, FixedClock)
    w.p.clock.set(w.t3 + dt.timedelta(hours=1))
    run = PipelineRunner(w.p).run(build_refresh(refresh_params(w.p, FSV, reference_id=w.ref_id)))
    assert run.status == "succeeded" and [t.task for t in run.tasks][-1] == "monitor"
    mon = run.output("monitor")
    assert mon["status"] == "alert" and "drift/psi/max_cart_value_7d" in mon["alerts"]


def test_monitor_cli_fail_on(drift_world: World, tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from featureops.cli.main import _register_subcommands, app

    _register_subcommands()
    w = drift_world
    repo_dir = Path(__file__).resolve().parents[2] / "feature_repo"
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        f"root: {w.p.ws.root.as_posix()}\nfeature_repo: {repo_dir.as_posix()}\n", encoding="utf-8"
    )
    now = (w.t3 + dt.timedelta(hours=1)).isoformat()
    base = ["monitor", "run", "--reference", w.ref_id, "--generation", w.g3, "--now", now]
    res = CliRunner().invoke(app, [*base, "--config", str(cfg), "--json"])
    assert res.exit_code == 0, res.output
    assert json.loads(res.stdout)["status"] == "alert"
    res = CliRunner().invoke(app, [*base, "--fail-on", "alert", "--config", str(cfg)])
    assert res.exit_code == 1
    ok_now = (w.t0 + dt.timedelta(hours=1)).isoformat()
    res = CliRunner().invoke(
        app,
        [
            "monitor",
            "run",
            "--reference",
            w.ref_id,
            "--generation",
            w.g1,
            "--now",
            ok_now,
            "--fail-on",
            "alert",
            "--config",
            str(cfg),
        ],
    )
    assert res.exit_code == 0, res.output
    assert parse_utc(now, field="now") > parse_utc(ok_now, field="now")


def test_monitor_reference_and_backfill_via_cli(drift_world: World, tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from featureops.cli.main import _register_subcommands, app
    from featureops.pipelines.backfill import backfill_params, build_backfill

    _register_subcommands()
    w = drift_world
    repo_dir = Path(__file__).resolve().parents[2] / "feature_repo"
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        f"root: {w.p.ws.root.as_posix()}\nfeature_repo: {repo_dir.as_posix()}\n", encoding="utf-8"
    )
    ref = w.p.registry.get_object("monitor_reference", w.ref_id).manifest
    dataset_id = ref["window"]["id"]
    res = CliRunner().invoke(
        app,
        [
            "monitor",
            "reference",
            "--dataset",
            dataset_id,
            "--split",
            "test",
            "--config",
            str(cfg),
            "--json",
        ],
    )
    assert res.exit_code == 0, res.output
    out = json.loads(res.stdout)
    assert out["reference_id"] == w.ref_id and "profile" not in out  # same frozen object
    params = backfill_params(
        w.p, FSV, w.t3 - dt.timedelta(hours=6), w.t3 - dt.timedelta(hours=6), chunk_points=1
    )
    bf = PipelineRunner(w.p).run(build_backfill(params)).output("finalize")["backfill_id"]
    res = CliRunner().invoke(
        app,
        [
            "monitor",
            "run",
            "--reference",
            w.ref_id,
            "--backfill",
            bf,
            "--config",
            str(cfg),
            "--json",
        ],
    )
    assert res.exit_code == 0, res.output
    rep = json.loads(res.stdout)
    assert rep["current"]["kind"] == "backfill" and rep["status"] == "alert"
    assert any(a["feature"] == "last_channel" for a in rep["alerts"])
    both = CliRunner().invoke(
        app,
        [
            "monitor",
            "run",
            "--reference",
            w.ref_id,
            "--backfill",
            bf,
            "--generation",
            w.g3,
            "--config",
            str(cfg),
        ],
    )
    assert both.exception is not None


def test_tiny_current_window_cannot_read_ok(drift_world: World) -> None:
    from featureops.monitoring.windows import generation_window

    w = drift_world
    win = generation_window(w.p, w.g1)
    win.table = win.table.slice(0, 50)
    rep = run_monitor(w.p, w.ref_id, window=win, now=w.t0 + dt.timedelta(hours=1), persist=False)
    row = next(c for c in rep.checks if c.name == "row_count")
    assert row.status == "warn" and rep.status == "warn"
