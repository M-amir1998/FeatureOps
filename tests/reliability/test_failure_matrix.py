"""Failure-injection matrix: crash, recover, converge to the clean result.

For every failpoint, a workspace copy runs the scenario with the failpoint
armed. The tests check four things:

1. the failpoint fired (``SimulatedCrash`` in-process, exit code 70 in a child);
2. the state left behind is the safe one (old head, old generation, ...);
3. after recovery, a one-hour-later re-run of the same command plus
   ``snapshots reconcile --apply``, every identity (snapshot ids, snapshot
   file row content, generation ids/rows/checksums, run ids, task keys and
   outputs, backfill chunk hashes) equals a clean run's, and every snapshot
   file still matches its recorded sha256;
4. nothing is left over (staging dirs, orphan segments, staging generations,
   temporary chunk files).

``raise`` unwinds ``with``/``finally`` blocks, so it tests exception safety.
``exit`` kills the process without unwinding, so it tests process death.
Neither simulates power loss: the OS page cache survives ``os._exit``.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import pytest

from featureops.demo.generator import source_schema
from featureops.failpoints import SimulatedCrash
from featureops.pipelines.runner import PipelineRunner
from featureops.platform import Platform
from tests.reliability import scenario as sc

REPO = Path(__file__).resolve().parents[2]
SRC = source_schema().source_id

# failpoint -> scenario step it interrupts
MATRIX = {
    "snapshot.after_staging": "ingest",
    "snapshot.before_commit": "ingest",
    "snapshot.after_commit": "ingest",
    "materialize.mid_write": "materialize",
    "materialize.before_publish": "materialize",
    "materialize.after_publish": "materialize",
    "pipeline.after.materialize": "refresh",
    "pipeline.before.parity": "refresh",
    "backfill.chunk_written": "backfill",
    "pipeline.before.chunk_0001": "backfill",
}
# kill-mode cases not already covered elsewhere (snapshot.before_commit is in
# test_ingest.py, pipeline.before.parity in test_pipelines.py)
KILL_CASES = [
    "snapshot.after_staging",
    "snapshot.after_commit",
    "materialize.mid_write",
    "materialize.before_publish",
    "materialize.after_publish",
    "pipeline.after.materialize",
    "backfill.chunk_written",
]


def _strip(output: dict[str, Any] | None) -> dict[str, Any] | None:
    if output is None:
        return None
    return {k: v for k, v in output.items() if k not in ("_reused_from",)}


def _content_digest(p: Platform, rel: str) -> str:
    hashes = pq.read_table(p.ws.resolve(rel), columns=["content_hash"]).column(0).to_pylist()
    return hashlib.sha256("\n".join(map(str, hashes)).encode()).hexdigest()


def fingerprint(p: Platform) -> dict[str, Any]:
    """Identity of everything the scenario produced (no timestamps or attempts)."""
    snaps = p.snapshots.list_snapshots(SRC)
    runner = PipelineRunner(p)
    runs: dict[str, Any] = {}
    for r in runner.list_runs(limit=100):
        rep = runner.status(r["run_id"])
        runs[r["run_id"]] = (
            rep.status,
            {t.task: (t.status, t.task_key, _strip(t.output)) for t in rep.tasks},
        )
    cur = p.online.current(sc.FSV)
    return {
        "head": p.snapshots.head(SRC),
        "snapshots": sorted(s.snapshot_id for s in snaps),
        # File bytes include the operational ``ingested_at`` column, so a later
        # retry writes different bytes for the same rows; identity is the rows'
        # content hashes (and every file must still match its recorded sha256).
        "files": sorted(
            {(f.path, f.rows, _content_digest(p, f.path)) for s in snaps for f in s.files}
        ),
        "verify": {s.snapshot_id: p.snapshots.verify(s.snapshot_id) for s in snaps},
        "generations": sorted(
            (g.generation_id, g.status, g.row_count, g.checksum)
            for g in p.online.list_generations(sc.FSV)
        ),
        "current": cur.generation_id if cur else None,
        "switches": [(s["from"], s["to"], s["action"]) for s in p.online.switch_log(sc.FSV)],
        "objects": {
            k: sorted(o.id for o in p.registry.list_objects(k))
            for k in ("segment", "snapshot", "feature_set", "generation", "backfill")
        },
        "generation_status": {
            o.id: p.registry.get_status("generation", o.id)
            for o in p.registry.list_objects("generation")
        },
        "runs": runs,
        "backfills": {
            o.id: [(c["path"], c["sha256"], c["rows"]) for c in o.manifest["chunks"]]
            for o in p.registry.list_objects("backfill")
        },
    }


def leftovers(p: Platform) -> dict[str, list[str]]:
    rec = p.snapshots.reconcile(dry_run=True)
    staging_gens = [
        g.generation_id for g in p.online.list_generations(sc.FSV) if g.status == "staging"
    ]
    tmp = sorted(x.name for x in p.ws.backfills_dir.rglob(".chunk-*.tmp"))
    return {**rec, "staging_generations": staging_gens, "tmp_chunks": tmp}


def _recover_and_finish(p: Platform, step: str) -> None:
    """Operator recovery: re-run the interrupted command, continue, reconcile."""
    sc.run_step(p, step, retry=True)
    for later in sc.STEPS[sc.STEPS.index(step) + 1 :]:
        sc.run_step(p, later)
    p.snapshots.reconcile(dry_run=False)


@pytest.fixture(scope="module")
def base(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("matrix") / "base"
    sc.prepare_base(root)
    return root


@pytest.fixture(scope="module")
def clean(base: Path, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    root = tmp_path_factory.mktemp("matrix") / "clean"
    shutil.copytree(base, root)
    p = sc.open_platform(root)
    sc.run_all(p)
    p.snapshots.reconcile(dry_run=False)
    assert all(not v for v in leftovers(p).values())
    fp = fingerprint(p)
    assert len(fp["snapshots"]) >= 3 and fp["backfills"] and len(fp["runs"]) == 2
    assert all(status == "succeeded" for status, _ in fp["runs"].values())
    return fp


def _copy(base: Path, tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    shutil.copytree(base, root)
    return root


def _safe_state(failpoint: str) -> Callable[[Platform, dict[str, Any]], None]:
    """Assertions on the state a crash at ``failpoint`` must leave behind."""

    def head_unchanged(p: Platform, before: dict[str, Any]) -> None:
        assert p.snapshots.head(SRC) == before["head"]

    def head_committed(p: Platform, before: dict[str, Any]) -> None:
        assert p.snapshots.head(SRC) != before["head"]

    def old_generation_serves(p: Platform, before: dict[str, Any]) -> None:
        cur = p.online.current(sc.FSV)
        assert cur is not None and cur.generation_id == before["current"]
        assert leftovers(p)["staging_generations"]

    def published_registry_behind(p: Platform, before: dict[str, Any]) -> None:
        cur = p.online.current(sc.FSV)
        assert cur is not None and cur.generation_id != before["current"]
        assert p.registry.get_status("generation", cur.generation_id) == "staged"

    def tasks(expect: dict[str, str]) -> Callable[[Platform, dict[str, Any]], None]:
        def check(p: Platform, before: dict[str, Any]) -> None:
            runner = PipelineRunner(p)
            run = runner.list_runs(limit=1)[0]
            rep = runner.status(run["run_id"])
            got = {t.task: t.status for t in rep.tasks if t.task in expect}
            assert got == expect and rep.interrupted
            assert not p.registry.list_objects("backfill")

        return check

    def tmp_chunk_left(p: Platform, before: dict[str, Any]) -> None:
        assert leftovers(p)["tmp_chunks"] and not p.registry.list_objects("backfill")

    return {
        "snapshot.after_staging": head_unchanged,
        "snapshot.before_commit": head_unchanged,
        "snapshot.after_commit": head_committed,
        "materialize.mid_write": old_generation_serves,
        "materialize.before_publish": old_generation_serves,
        "materialize.after_publish": published_registry_behind,
        "pipeline.after.materialize": tasks({"materialize": "succeeded", "parity": "pending"}),
        "pipeline.before.parity": tasks({"materialize": "succeeded", "parity": "running"}),
        "backfill.chunk_written": tmp_chunk_left,
        "pipeline.before.chunk_0001": tasks({"chunk_0000": "succeeded", "chunk_0001": "running"}),
    }[failpoint]


def _before(p: Platform) -> dict[str, Any]:
    cur = p.online.current(sc.FSV)
    return {"head": p.snapshots.head(SRC), "current": cur.generation_id if cur else None}


@pytest.mark.parametrize("failpoint", list(MATRIX))
def test_raise_then_recover_converges(
    failpoint: str,
    base: Path,
    clean: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    step = MATRIX[failpoint]
    p = sc.open_platform(_copy(base, tmp_path))
    for earlier in sc.STEPS[: sc.STEPS.index(step)]:
        sc.run_step(p, earlier)
    before = _before(p)
    monkeypatch.setenv("FEATUREOPS_FAILPOINTS", f"{failpoint}:raise")
    with pytest.raises(SimulatedCrash):
        sc.run_step(p, step)
    monkeypatch.delenv("FEATUREOPS_FAILPOINTS")
    _safe_state(failpoint)(p, before)
    _recover_and_finish(p, step)
    assert leftovers(p) == {k: [] for k in leftovers(p)}
    assert fingerprint(p) == clean
    if failpoint == "materialize.after_publish":
        recovered = p.registry.audit_log(kind="materialize.publish_recovered")
        assert [e["detail"]["via"] for e in recovered] == ["retry"]


@pytest.mark.parametrize("failpoint", KILL_CASES)
def test_killed_process_then_recover_converges(
    failpoint: str, base: Path, clean: dict[str, Any], tmp_path: Path
) -> None:
    step = MATRIX[failpoint]
    root = _copy(base, tmp_path)
    env = {**os.environ, "FEATUREOPS_FAILPOINTS": f"{failpoint}:exit"}
    before = _before(sc.open_platform(root))
    proc = subprocess.run(
        [sys.executable, "-m", "tests.reliability.scenario", str(root), step],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert proc.returncode == 70, proc.stderr[-2000:]
    p = sc.open_platform(root)
    _safe_state(failpoint)(p, before)
    _recover_and_finish(p, step)
    assert leftovers(p) == {k: [] for k in leftovers(p)}
    assert fingerprint(p) == clean


def test_online_reconcile_cli_repairs_registry_after_publish_crash(
    base: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    from featureops.cli.main import _register_subcommands, app

    root = _copy(base, tmp_path)
    p = sc.open_platform(root)
    sc.run_step(p, "ingest")
    monkeypatch.setenv("FEATUREOPS_FAILPOINTS", "materialize.after_publish:raise")
    with pytest.raises(SimulatedCrash):
        sc.run_step(p, "materialize")
    monkeypatch.delenv("FEATUREOPS_FAILPOINTS")
    cur = p.online.current(sc.FSV)
    assert cur is not None and p.registry.get_status("generation", cur.generation_id) == "staged"
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        f"root: {root.as_posix()}\nfeature_repo: {(REPO / 'feature_repo').as_posix()}\n",
        encoding="utf-8",
    )
    _register_subcommands()
    res = CliRunner().invoke(app, ["online", "reconcile", sc.FSV, "--config", str(cfg)])
    assert res.exit_code == 0, res.output
    assert cur.generation_id in res.output
    assert p.registry.get_status("generation", cur.generation_id) == "published"
    events = p.registry.audit_log(kind="materialize.publish_recovered")
    assert [e["detail"]["via"] for e in events] == ["reconcile"]
