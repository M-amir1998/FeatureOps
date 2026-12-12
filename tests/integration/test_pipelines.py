"""Durable pipeline runner, built-in refresh pipeline and resumable backfills."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import pytest

from featureops.demo.generator import generate
from featureops.errors import InvalidInputError, TransientError
from featureops.failpoints import SimulatedCrash
from featureops.offline.oracle import values_equal
from featureops.pipelines.backfill import backfill_params, build_backfill, plan
from featureops.pipelines.definitions import build_refresh, refresh_params
from featureops.pipelines.runner import PipelineRunner, PipelineSpec, Task, TaskContext
from featureops.platform import Platform
from featureops.timeutil import iso
from tests.conftest import ingest_until, make_platform, small_scenario
from tests.helpers import ts

FSV = "customer_activity@v1"


# ---------------------------------------------------------------- toy DAGs
class Toy:
    """Task functions with call counters and switchable failures."""

    def __init__(self) -> None:
        self.calls: Counter[str] = Counter()
        self.fail: dict[str, BaseException | None] = {}
        self.transient_left: dict[str, int] = {}

    def fn(self, name: str) -> Any:
        def run(ctx: TaskContext) -> dict[str, Any]:
            self.calls[name] += 1
            if self.transient_left.get(name, 0) > 0:
                self.transient_left[name] -= 1
                raise TransientError(f"{name} flaky")
            exc = self.fail.get(name)
            if exc is not None:
                raise exc
            return {"task": name, "upstream": sorted(ctx.upstream), "x": ctx.params.get("x")}

        return run


def toy_spec(toy: Toy, x: int = 1, a_input: int = 0, **task_kw: Any) -> PipelineSpec:
    return PipelineSpec(
        "toy",
        1,
        {"x": x, "a_input": a_input},
        (
            Task("a", toy.fn("a"), inputs={"a": a_input}, **task_kw),
            Task("b", toy.fn("b"), deps=("a",), inputs={"x": x}, **task_kw),
            Task("c", toy.fn("c"), inputs={"x": x}, **task_kw),
            Task("d", toy.fn("d"), deps=("b", "c"), **task_kw),
        ),
    )


def _runner(p: Platform) -> tuple[PipelineRunner, list[float]]:
    sleeps: list[float] = []
    return PipelineRunner(p, backoff_s=0.1, max_backoff_s=0.15, sleep=sleeps.append), sleeps


def _statuses(rep: Any) -> dict[str, str]:
    return {t.task: t.status for t in rep.tasks}


def test_order_cycles_and_unknown_deps(tmp_path: Path) -> None:
    toy = Toy()
    spec = toy_spec(toy)
    assert [t.name for t in spec.order()] == ["a", "b", "c", "d"]
    cyc = PipelineSpec(
        "cyc", 1, {}, (Task("a", toy.fn("a"), deps=("b",)), Task("b", toy.fn("b"), deps=("a",)))
    )
    with pytest.raises(InvalidInputError, match="cycle"):
        cyc.order()
    with pytest.raises(InvalidInputError, match="unknown"):
        PipelineSpec("u", 1, {}, (Task("a", toy.fn("a"), deps=("zz",)),)).order()


def test_task_keys_are_a_merkle_chain() -> None:
    toy = Toy()
    k1 = toy_spec(toy, x=1, a_input=0).task_keys()
    k2 = toy_spec(toy, x=1, a_input=5).task_keys()  # only a's input changed
    assert k1["a"] != k2["a"] and k1["b"] != k2["b"] and k1["d"] != k2["d"]
    assert k1["c"] == k2["c"]  # independent branch unaffected
    assert toy_spec(toy).run_id() == toy_spec(toy).run_id()


def test_success_then_duplicate_run_is_idempotent(tmp_path: Path) -> None:
    p = make_platform(tmp_path / "ws")
    toy = Toy()
    runner, _ = _runner(p)
    rep = runner.run(toy_spec(toy))
    assert rep.status == "succeeded" and set(_statuses(rep).values()) == {"succeeded"}
    assert rep.output("d")["upstream"] == ["b", "c"]
    again = runner.run(toy_spec(toy))
    assert again.status == "already_succeeded" and again.run_id == rep.run_id
    assert toy.calls == Counter({"a": 1, "b": 1, "c": 1, "d": 1})


def test_transient_errors_retry_with_bounded_backoff(tmp_path: Path) -> None:
    p = make_platform(tmp_path / "ws")
    toy = Toy()
    toy.transient_left["b"] = 2
    runner, sleeps = _runner(p)
    rep = runner.run(toy_spec(toy, retries=2))
    assert rep.status == "succeeded"
    b = next(t for t in rep.tasks if t.task == "b")
    assert b.attempts == 3 and toy.calls["b"] == 3 and b.error is None
    assert sleeps == [0.1, 0.15]  # exponential, capped at max_backoff_s


def test_retries_exhausted_and_permanent_errors_fail_fast(tmp_path: Path) -> None:
    p = make_platform(tmp_path / "ws")
    toy = Toy()
    toy.transient_left["a"] = 5
    toy.fail["c"] = ValueError("bad input")
    runner, _ = _runner(p)
    rep = runner.run(toy_spec(toy, retries=1))
    st = _statuses(rep)
    assert rep.status == "failed"
    assert st == {"a": "failed", "b": "upstream_failed", "c": "failed", "d": "upstream_failed"}
    assert toy.calls["a"] == 2 and toy.calls["c"] == 1 and toy.calls["b"] == 0
    a = next(t for t in rep.tasks if t.task == "a")
    assert a.error is not None and a.error.startswith("transient")


def test_dependency_failure_then_resume_runs_only_what_is_missing(tmp_path: Path) -> None:
    p = make_platform(tmp_path / "ws")
    toy = Toy()
    toy.fail["b"] = RuntimeError("boom")
    runner, _ = _runner(p)
    rep = runner.run(toy_spec(toy))
    assert _statuses(rep) == {
        "a": "succeeded",
        "b": "failed",
        "c": "succeeded",  # independent branch still ran
        "d": "upstream_failed",
    }
    toy.fail["b"] = None
    resumed = runner.resume(rep.run_id, lambda params: toy_spec(toy, **params))
    assert resumed.status == "succeeded"
    assert toy.calls == Counter({"a": 1, "b": 2, "c": 1, "d": 1})
    assert next(t for t in resumed.tasks if t.task == "b").attempts == 2


def test_crash_mid_run_leaves_truthful_state_and_resumes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = make_platform(tmp_path / "ws")
    toy = Toy()
    runner, _ = _runner(p)
    monkeypatch.setenv("FEATUREOPS_FAILPOINTS", "pipeline.after.c:raise")
    with pytest.raises(SimulatedCrash):
        runner.run(toy_spec(toy))
    st = runner.status(toy_spec(toy).run_id())
    assert st.status == "running" and st.interrupted  # nobody holds the writer lock
    assert _statuses(st) == {"a": "succeeded", "b": "succeeded", "c": "succeeded", "d": "pending"}
    monkeypatch.delenv("FEATUREOPS_FAILPOINTS")
    done = runner.resume(st.run_id, lambda params: toy_spec(toy, **params))
    assert done.status == "succeeded" and toy.calls == Counter({"a": 1, "b": 1, "c": 1, "d": 1})


def test_crash_inside_task_reexecutes_that_task(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = make_platform(tmp_path / "ws")
    toy = Toy()
    runner, _ = _runner(p)
    monkeypatch.setenv("FEATUREOPS_FAILPOINTS", "pipeline.before.b:raise")
    with pytest.raises(SimulatedCrash):
        runner.run(toy_spec(toy))
    st = runner.status(toy_spec(toy).run_id())
    assert _statuses(st)["b"] == "running"
    monkeypatch.delenv("FEATUREOPS_FAILPOINTS")
    done = runner.run(toy_spec(toy))  # re-submitting the same parameters also resumes
    assert done.status == "succeeded" and toy.calls["a"] == 1 and toy.calls["b"] == 1


def test_succeeded_task_keys_are_reused_across_runs(tmp_path: Path) -> None:
    p = make_platform(tmp_path / "ws")
    toy = Toy()
    runner, _ = _runner(p)
    first = runner.run(toy_spec(toy, x=1))
    second = runner.run(toy_spec(toy, x=2))  # a keeps its key; b, c, d change
    assert second.run_id != first.run_id and second.status == "succeeded"
    a = next(t for t in second.tasks if t.task == "a")
    assert a.reused_from == first.run_id
    assert toy.calls == Counter({"a": 1, "b": 2, "c": 2, "d": 2})


def test_verify_hook_rejects_stale_output(tmp_path: Path) -> None:
    p = make_platform(tmp_path / "ws")
    toy = Toy()
    runner, _ = _runner(p)
    ok = {"value": True}
    spec = PipelineSpec("v", 1, {}, (Task("a", toy.fn("a"), verify=lambda _p, _o: ok["value"]),))
    runner.run(spec)
    ok["value"] = False
    other = PipelineSpec(
        "v", 1, {"n": 2}, (Task("a", toy.fn("a"), verify=lambda _p, _o: ok["value"]),)
    )
    rep = runner.run(other)
    assert rep.status == "succeeded" and toy.calls["a"] == 2  # not reused: verify failed
    assert rep.tasks[0].reused_from is None


# ---------------------------------------------------------------- refresh pipeline
def _prepared(tmp_path: Path) -> tuple[Platform, Any]:
    data = generate(small_scenario())
    p = make_platform(tmp_path / "ws")
    repo = p.repo()
    fs = repo.feature_sets[FSV]
    p.features.register(fs, repo.source_for(fs))
    return p, data


def test_refresh_pipeline_is_idempotent_and_reruns_on_new_source_data(tmp_path: Path) -> None:
    p, data = _prepared(tmp_path)
    s1 = ingest_until(p, data, ts(24 * 12 + 6))
    runner, _ = _runner(p)
    r1 = runner.run(build_refresh(refresh_params(p, FSV)))
    assert r1.status == "succeeded", r1.to_dict()
    gen1 = r1.output("materialize")["generation_id"]
    assert r1.output("verify_snapshot")["snapshot_id"] == s1
    assert r1.output("parity")["passed"] and r1.output("parity")["mismatches"] == 0
    cur = p.online.current(FSV)
    assert cur is not None and cur.generation_id == gen1
    assert runner.run(build_refresh(refresh_params(p, FSV))).status == "already_succeeded"
    ingest_until(p, data, ts(24 * 15 + 6))  # changed source -> new params -> new run
    r2 = runner.run(build_refresh(refresh_params(p, FSV)))
    assert r2.run_id != r1.run_id and r2.status == "succeeded"
    assert r2.output("materialize")["previous_generation_id"] == gen1
    keys1 = {t.task: t.task_key for t in r1.tasks}
    keys2 = {t.task: t.task_key for t in r2.tasks}
    assert all(keys1[k] != keys2[k] for k in keys1)


def test_refresh_parity_gate_failure_fails_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from featureops.materialize import parity as parity_mod

    p, data = _prepared(tmp_path)
    ingest_until(p, data, ts(24 * 12 + 6))
    real = parity_mod.check_parity

    def broken(*args: Any, **kwargs: Any) -> Any:
        rep = real(*args, **kwargs)
        rep.passed, rep.mismatches = False, 1
        return rep

    monkeypatch.setattr(parity_mod, "check_parity", broken)
    rep = PipelineRunner(p).run(build_refresh(refresh_params(p, FSV)))
    st = _statuses(rep)
    assert rep.status == "failed" and st["parity"] == "failed" and st["materialize"] == "succeeded"
    parity_task = next(t for t in rep.tasks if t.task == "parity")
    assert parity_task.error is not None and parity_task.error.startswith("gate_failed")


# ---------------------------------------------------------------- backfills
def test_backfill_dry_run_writes_nothing(tmp_path: Path) -> None:
    p, data = _prepared(tmp_path)
    ingest_until(p, data, ts(24 * 14 + 6))
    params = backfill_params(p, FSV, ts(24 * 8), ts(24 * 13), step="1d", chunk_points=2)
    est = plan(p, params)
    assert est["dry_run"] and est["time_points"] == 6 and est["chunks"] == 3
    assert est["rows_upper_bound"] >= est["entities_at_end"] > 0
    assert est["completed_tasks"] == [] and est["online_store_touched"] is False
    assert not (p.ws.backfills_dir / est["backfill_id"]).exists()
    assert PipelineRunner(p).list_runs() == []


def test_backfill_end_beyond_watermark_is_refused(tmp_path: Path) -> None:
    p, data = _prepared(tmp_path)
    ingest_until(p, data, ts(24 * 14 + 6))
    with pytest.raises(InvalidInputError) as exc:
        backfill_params(p, FSV, ts(24 * 8), ts(24 * 14 + 6))
    assert exc.value.details["reason"] == "cutoff_beyond_watermark"


def test_backfill_matches_materialization_and_never_moves_online_pointer(tmp_path: Path) -> None:
    p, data = _prepared(tmp_path)
    ingest_until(p, data, ts(24 * 14 + 6))
    gen = p.materializer.materialize(FSV)  # as_of = watermark = day 14 00:00
    before = p.online.current(FSV)
    switches = len(p.online.switch_log(FSV))
    params = backfill_params(p, FSV, ts(24 * 10), ts(24 * 14), step="1d", chunk_points=2)
    rep = PipelineRunner(p).run(build_backfill(params))
    assert rep.status == "succeeded"
    after = p.online.current(FSV)
    assert before is not None and after is not None
    assert after.generation_id == before.generation_id
    assert len(p.online.switch_log(FSV)) == switches  # pointer never switched
    fin = rep.output("finalize")
    manifest = json.loads(
        (p.ws.backfills_dir / fin["backfill_id"] / "manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["points"] == 5 and len(manifest["chunks"]) == 3
    assert p.registry.find_object("backfill", fin["backfill_id"]) is not None
    last = pq.read_table(p.ws.resolve(manifest["chunks"][-1]["path"])).to_pylist()
    last = [r for r in last if iso(r["prediction_time"]) == gen.as_of]
    online = {
        r.entity_key: r.values
        for r in p.online.get_features([r["observation_id"] for r in last], FSV).records
    }
    fs = p.features.get(FSV).definition
    bad = [
        (r["observation_id"], n)
        for r in last
        for n in fs.feature_names
        if not values_equal(r[n], (online[r["observation_id"]] or {}).get(n))
    ]
    assert last and not bad, bad[:5]


def test_backfill_resume_after_crash_and_partial_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p, data = _prepared(tmp_path)
    ingest_until(p, data, ts(24 * 14 + 6))
    params = backfill_params(p, FSV, ts(24 * 8), ts(24 * 13), step="1d", chunk_points=2)
    spec = build_backfill(params)
    runner = PipelineRunner(p)
    # crash after chunk_0001's file is written but before its rename -> partial .tmp left
    monkeypatch.setenv("FEATUREOPS_FAILPOINTS", "backfill.chunk_written:raise")
    with pytest.raises(SimulatedCrash):
        runner.run(spec)
    monkeypatch.delenv("FEATUREOPS_FAILPOINTS")
    out_dir = p.ws.backfills_dir / str(plan(p, params)["backfill_id"])
    assert list(out_dir.glob(".chunk-*.tmp")) and not list(out_dir.glob("chunk-*.parquet"))
    # second attempt crashes later, after chunk_0000 succeeded
    monkeypatch.setenv("FEATUREOPS_FAILPOINTS", "pipeline.before.chunk_0001:raise")
    with pytest.raises(SimulatedCrash):
        runner.run(spec)
    monkeypatch.delenv("FEATUREOPS_FAILPOINTS")
    assert plan(p, params)["completed_tasks"] == ["chunk_0000"]
    first = out_dir / "chunk-0000.parquet"
    good_sha = runner.status(spec.run_id()).output("chunk_0000")["sha256"]
    first.write_bytes(b"truncated")  # partial/corrupt output of a 'succeeded' chunk
    done = runner.resume(spec.run_id(), build_backfill)
    assert done.status == "succeeded"
    assert done.output("chunk_0000")["sha256"] == good_sha  # recomputed, bit-identical
    assert not list(out_dir.glob(".chunk-*.tmp"))
    assert sorted(f.name for f in out_dir.glob("chunk-*.parquet")) == [
        "chunk-0000.parquet",
        "chunk-0001.parquet",
        "chunk-0002.parquet",
    ]


def test_backfill_modes_are_explicit_and_distinct(tmp_path: Path) -> None:
    p, data = _prepared(tmp_path)
    ingest_until(p, data, ts(24 * 14 + 6))
    known = backfill_params(p, FSV, ts(24 * 9), ts(24 * 9), mode="as_known")
    revised = backfill_params(p, FSV, ts(24 * 9), ts(24 * 9), mode="as_revised")
    assert known["mode"] == "as_known" and revised["mode"] == "as_revised"
    runner = PipelineRunner(p)
    r_known = runner.run(build_backfill(known))
    r_revised = runner.run(build_backfill(revised))
    assert r_known.run_id != r_revised.run_id
    t_known = pq.read_table(p.ws.resolve(r_known.output("chunk_0000")["path"])).to_pylist()
    t_rev = pq.read_table(p.ws.resolve(r_revised.output("chunk_0000")["path"])).to_pylist()
    names = p.features.get(FSV).definition.feature_names
    differs = sum(
        1
        for a, b in zip(t_known, t_rev, strict=True)
        for n in names
        if not values_equal(a[n], b[n])
    )
    assert differs > 0  # late uploads and corrections are visible only in as_revised
    with pytest.raises(InvalidInputError):
        backfill_params(p, FSV, ts(24 * 9), ts(24 * 9), mode="latest")


# ---------------------------------------------------------------- CLI
def test_pipeline_and_backfill_cli(tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from featureops.cli.main import _register_subcommands, app

    _register_subcommands()
    p, data = _prepared(tmp_path)
    ingest_until(p, data, ts(24 * 14 + 6))
    repo_dir = Path(__file__).resolve().parents[2] / "feature_repo"
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        f"root: {p.ws.root.as_posix()}\nfeature_repo: {repo_dir.as_posix()}\n", encoding="utf-8"
    )
    cli = CliRunner()

    def run(*args: str) -> dict[str, Any]:
        res = cli.invoke(app, [*args, "--config", str(cfg), "--json"])
        assert res.exit_code == 0, res.output
        return dict(json.loads(res.stdout))

    rep = run("pipeline", "run", "refresh", "--feature-set", FSV)
    assert rep["status"] == "succeeded"
    assert run("pipeline", "status", rep["run_id"])["status"] == "succeeded"
    assert [r["run_id"] for r in run("pipeline", "list")["runs"]] == [rep["run_id"]]
    assert run("pipeline", "resume", rep["run_id"])["status"] == "already_succeeded"
    args = ("--feature-set", FSV, "--start", iso(ts(24 * 12)), "--end", iso(ts(24 * 13)))
    est = run("backfill", "run", *args, "--dry-run")
    assert est["dry_run"] and est["time_points"] == 2
    bf = run("backfill", "run", *args)
    assert bf["status"] == "succeeded" and bf["run_id"] == est["run_id"]
    bad = cli.invoke(app, ["pipeline", "run", "nope", "--feature-set", FSV, "--config", str(cfg)])
    assert isinstance(bad.exception, InvalidInputError)  # main() maps it to exit code 2
