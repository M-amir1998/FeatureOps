from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pyarrow.compute as pc
import pytest

from featureops.demo.generator import ScenarioConfig, generate
from featureops.failpoints import SimulatedCrash
from tests.conftest import Env, make_env
from tests.helpers import ev, events_schema, events_table


def _batch1() -> list[dict[str, object]]:
    return [
        ev("e1", "c1", 1),
        ev("e2", "c1", 2, av=5),
        ev("e3", "c2", 3, etype="view", amount=None),
    ]


def test_ingest_publishes_and_retry_is_idempotent(env: Env) -> None:
    schema = events_schema()
    r1 = env.snapshots.ingest(schema, events_table(_batch1()))
    assert r1.status == "published" and r1.new_rows == 3 and r1.parent_snapshot_id is None
    assert env.snapshots.head("customer_events") == r1.snapshot_id
    assert env.snapshots.verify(r1.snapshot_id) == []
    env.clock.advance(__import__("datetime").timedelta(hours=5))
    r2 = env.snapshots.ingest(schema, events_table(_batch1()))
    assert r2.status == "no_change" and r2.identical_existing == 3
    assert r2.snapshot_id == r1.snapshot_id


def test_snapshot_identity_is_independent_of_batching_and_clock(tmp_path: Path) -> None:
    schema = events_schema()
    rows = [*_batch1(), ev("e4", "c3", 4), ev("e1", "c1", 1, av=30, rev=1, amount=4.0)]
    a = make_env(tmp_path / "a")
    ra = a.snapshots.ingest(schema, events_table(rows))
    b = make_env(tmp_path / "b")
    b.clock.advance(__import__("datetime").timedelta(days=3))
    b.snapshots.ingest(schema, events_table(rows[:2]))
    rb = b.snapshots.ingest(schema, events_table(rows[2:]))
    assert ra.snapshot_id == rb.snapshot_id


def test_conflicting_retry_is_quarantined_not_overwritten(env: Env) -> None:
    schema = events_schema()
    r1 = env.snapshots.ingest(schema, events_table(_batch1()))
    changed = [ev("e1", "c1", 1, amount=999.0)]
    r2 = env.snapshots.ingest(schema, events_table(changed))
    assert r2.status == "no_change" and r2.reason_counts == {"conflict_with_snapshot": 1}
    assert r2.quarantine_path is not None
    assert env.ws.resolve(r2.quarantine_path).is_file()
    assert env.snapshots.head("customer_events") == r1.snapshot_id
    mismatch = [ev("e1", "c9", 1, av=40, rev=1)]
    r3 = env.snapshots.ingest(schema, events_table(mismatch))
    assert r3.reason_counts == {"revision_entity_mismatch": 1}


def test_new_snapshot_keeps_old_snapshot_immutable(env: Env) -> None:
    schema = events_schema()
    r1 = env.snapshots.ingest(schema, events_table(_batch1()))
    r2 = env.snapshots.ingest(schema, events_table([ev("e9", "c1", 50)]))
    assert r2.parent_snapshot_id == r1.snapshot_id and r2.snapshot_id != r1.snapshot_id
    old = env.snapshots.read_table(r1.snapshot_id)
    new = env.snapshots.read_table(r2.snapshot_id)
    assert old.num_rows == 3 and new.num_rows == 4
    assert "e9" not in old.column("event_id").to_pylist()


def test_crash_before_commit_leaves_head_unchanged_and_recovers(
    env: Env, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    schema = events_schema()
    r1 = env.snapshots.ingest(schema, events_table(_batch1()))
    monkeypatch.setenv("FEATUREOPS_FAILPOINTS", "snapshot.before_commit:raise")
    with pytest.raises(SimulatedCrash):
        env.snapshots.ingest(schema, events_table([ev("e9", "c1", 50)]))
    assert env.snapshots.head("customer_events") == r1.snapshot_id
    orphans = env.snapshots.reconcile(dry_run=True)
    assert len(orphans["orphan_segments"]) == 1
    monkeypatch.delenv("FEATUREOPS_FAILPOINTS")
    r2 = env.snapshots.ingest(schema, events_table([ev("e9", "c1", 50)]))
    assert r2.status == "published"
    assert env.snapshots.reconcile(dry_run=True)["orphan_segments"] == []
    clean = make_env(tmp_path / "clean")
    clean.snapshots.ingest(schema, events_table(_batch1()))
    assert clean.snapshots.ingest(schema, events_table([ev("e9", "c1", 50)])).snapshot_id == (
        r2.snapshot_id
    )


def test_process_kill_before_commit(env: Env, tmp_path: Path) -> None:
    schema = events_schema()
    r1 = env.snapshots.ingest(schema, events_table(_batch1()))
    script = tmp_path / "crash.py"
    script.write_text(
        "import sys\n"
        "from pathlib import Path\n"
        "from tests.conftest import make_env\n"
        "from tests.helpers import ev, events_schema, events_table\n"
        "e = make_env(Path(sys.argv[1]))\n"
        "e.snapshots.ingest(events_schema(), events_table([ev('e9', 'c1', 50)]))\n"
    )
    proc = subprocess.run(
        [sys.executable, str(script), str(env.ws.root)],
        env={
            **__import__("os").environ,
            "FEATUREOPS_FAILPOINTS": "snapshot.before_commit:exit",
            "PYTHONPATH": str(Path(__file__).resolve().parents[2]),
        },
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 70, proc.stderr
    assert env.snapshots.head("customer_events") == r1.snapshot_id
    assert env.snapshots.verify(r1.snapshot_id) == []


def test_corruption_is_detected(env: Env) -> None:
    r1 = env.snapshots.ingest(events_schema(), events_table(_batch1()))
    f = env.snapshots.get_snapshot(str(r1.snapshot_id)).files[0]
    p = env.ws.resolve(f.path)
    data = bytearray(p.read_bytes())
    data[len(data) // 2] ^= 0xFF
    p.write_bytes(bytes(data))
    assert any("checksum" in x for x in env.snapshots.verify(str(r1.snapshot_id)))


def test_generator_is_deterministic_and_ingests(env: Env) -> None:
    cfg = ScenarioConfig(n_customers=40, days=10, obs_start_day=3)
    a, b = generate(cfg), generate(cfg)
    assert a.events.equals(b.events) and a.observations.equals(b.observations)
    c = generate(ScenarioConfig(n_customers=40, days=10, obs_start_day=3, seed=1))
    assert not a.events.equals(c.events)
    from featureops.demo.generator import source_schema

    schema = source_schema()
    total_rejected = 0
    for b in a.batches:
        env.clock.set(b.ingest_at)
        rep = env.snapshots.ingest(schema, b.table, watermark=b.watermark)
        total_rejected += rep.rejected
        assert rep.late_rows == 0  # batches are cut by availability: no watermark violation
    assert total_rejected == a.stats["invalid_injected"]
    head = env.snapshots.head("customer_events")
    assert head is not None
    table = env.snapshots.read_table(head)
    assert table.num_rows == a.events.num_rows - a.stats["invalid_injected"]
    assert pc.max(table.column("revision")).as_py() >= 0
