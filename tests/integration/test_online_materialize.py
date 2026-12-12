from __future__ import annotations

import datetime as dt
import threading
from pathlib import Path

import pyarrow as pa
import pytest

from featureops.contracts.entities import encode_entity_key
from featureops.demo.generator import generate
from featureops.errors import (
    ConflictError,
    IncompatibleError,
    IntegrityError,
    InvalidInputError,
    NotFoundError,
)
from featureops.failpoints import SimulatedCrash
from featureops.materialize.parity import check_parity
from featureops.offline.historical import CutoffPolicy
from featureops.offline.oracle import values_equal
from featureops.online.store import (
    SQLiteOnlineStore,
    encode_payload,
    generation_age_seconds,
    rows_checksum,
)
from featureops.platform import Platform
from featureops.timeutil import FixedClock, iso, parse_utc
from tests.conftest import ingest_until, make_platform, small_scenario
from tests.helpers import ts

FSV = "customer_activity@v1"


def _manifest(names: list[str], dtypes: list[str]) -> dict[str, object]:
    return {"feature_names": names, "dtypes": dtypes, "empty_history_values": [0] * len(names)}


def test_online_store_contract(tmp_path: Path) -> None:
    store = SQLiteOnlineStore(tmp_path / "o.db", clock=FixedClock(ts(0)))
    man = _manifest(["a", "b", "c"], ["int64", "float64", "string"])
    rows = [
        ("s2:k1", encode_payload([1, 2.5, "x"], None)),
        ("s2:k2", encode_payload([None, 3.0, None], "2026-01-01T00:00:00.000000Z")),
    ]
    store.begin_generation(
        "gen_aaaaaaaaaaaaaaaa", "fs@v1", "fp", "2026-01-02T00:00:00.000000Z", man
    )
    store.write_batch("gen_aaaaaaaaaaaaaaaa", rows)
    with pytest.raises(NotFoundError):  # staging is never readable via current
        store.get_features(["s2:k1"], "fs@v1")
    with pytest.raises(IntegrityError):
        store.publish("gen_aaaaaaaaaaaaaaaa", expected_rows=2, expected_checksum="bad")
    store.publish("gen_aaaaaaaaaaaaaaaa", expected_rows=2, expected_checksum=rows_checksum(rows))
    res = store.get_features(["s2:k2", "s2:zz", "s2:k1"], "fs@v1")
    assert [r.status for r in res.records] == ["ok", "missing_entity", "ok"]
    assert res.records[2].values == {"a": 1, "b": 2.5, "c": "x"}
    assert isinstance(res.records[2].values["a"], int)
    assert res.records[0].values == {"a": None, "b": 3.0, "c": None}
    with pytest.raises(IncompatibleError):
        store.get_features(["s2:k1"], "other@v1", "gen_aaaaaaaaaaaaaaaa")
    with pytest.raises(NotFoundError):
        store.get_features(["s2:k1"], "other@v1")
    # an older as_of cannot silently replace the current generation
    store.begin_generation(
        "gen_bbbbbbbbbbbbbbbb", "fs@v1", "fp", "2026-01-01T00:00:00.000000Z", man
    )
    store.write_batch("gen_bbbbbbbbbbbbbbbb", rows[:1])
    with pytest.raises(ConflictError):
        store.publish(
            "gen_bbbbbbbbbbbbbbbb", expected_rows=1, expected_checksum=rows_checksum(rows[:1])
        )
    reopened = SQLiteOnlineStore(tmp_path / "o.db")
    cur = reopened.current("fs@v1")
    assert cur is not None and cur.generation_id == "gen_aaaaaaaaaaaaaaaa"
    assert generation_age_seconds(cur, parse_utc("2026-01-02T06:00:00Z")) == 6 * 3600


def _prepared(tmp_path: Path) -> tuple[Platform, object]:
    data = generate(small_scenario())
    p = make_platform(tmp_path / "ws")
    repo = p.repo()
    fs = repo.feature_sets[FSV]
    p.features.register(fs, repo.source_for(fs))
    return p, data


def _all_keys(p: Platform) -> list[str]:
    gen = p.online.current(FSV)
    assert gen is not None
    import sqlite3

    conn = sqlite3.connect(p.ws.online_path)
    try:
        return [
            r[0]
            for r in conn.execute(
                "SELECT entity_key FROM feature_rows WHERE generation_id=? ORDER BY entity_key",
                (gen.generation_id,),
            )
        ]
    finally:
        conn.close()


def test_materialize_idempotent_parity_and_rollback(tmp_path: Path) -> None:
    p, data = _prepared(tmp_path)
    t1, t2 = ts(24 * 14), ts(24 * 18)
    s1 = ingest_until(p, data, t1)  # type: ignore[arg-type]
    r1 = p.materializer.materialize(FSV)
    assert r1.status == "published" and r1.snapshot_id == s1 and r1.rows > 0
    again = p.materializer.materialize(FSV)
    assert again.status == "already_published" and again.generation_id == r1.generation_id
    entity = p.repo().sources["customer_events"].entity
    keys = [*_all_keys(p), encode_entity_key(entity, ["c_unknown"])]
    reg = p.features.get(FSV)
    parity = check_parity(p.retriever, p.online, reg, entity, keys)
    assert parity.passed and parity.compared_entities == len(keys), parity.examples
    ingest_until(p, data, t2)  # type: ignore[arg-type]
    r2 = p.materializer.materialize(FSV)
    assert r2.previous_generation_id == r1.generation_id
    assert check_parity(p.retriever, p.online, reg, entity, _all_keys(p)).passed
    p.materializer.rollback(FSV, r1.generation_id, reason="test")
    cur = p.online.current(FSV)
    assert cur is not None and cur.generation_id == r1.generation_id
    assert [e["action"] for e in p.online.switch_log(FSV)] == [
        "materialize",
        "materialize",
        "rollback:test",
    ]
    # retention never removes current or previous
    assert p.online.prune(FSV, keep=1, dry_run=True) == []


@pytest.mark.parametrize("failpoint", ["materialize.mid_write", "materialize.before_publish"])
def test_crash_during_materialization_keeps_previous_generation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failpoint: str
) -> None:
    p, data = _prepared(tmp_path)
    t1, t2 = ts(24 * 12), ts(24 * 16)
    ingest_until(p, data, t1)  # type: ignore[arg-type]
    r1 = p.materializer.materialize(FSV)
    ingest_until(p, data, t2)  # type: ignore[arg-type]
    p.materializer.write_batch = 10  # several batches so mid_write leaves partial staging
    monkeypatch.setenv("FEATUREOPS_FAILPOINTS", f"{failpoint}:raise")
    with pytest.raises(SimulatedCrash):
        p.materializer.materialize(FSV)
    cur = p.online.current(FSV)
    assert cur is not None and cur.generation_id == r1.generation_id
    keys = _all_keys(p)
    assert all(r.status == "ok" for r in p.online.get_features(keys, FSV).records)
    assert p.materializer.reconcile(FSV)["staging_generations"]
    monkeypatch.delenv("FEATUREOPS_FAILPOINTS")
    assert isinstance(p.clock, FixedClock)
    p.clock.advance(dt.timedelta(hours=1))  # the retry happens later: run metadata differs
    r2 = p.materializer.materialize(FSV)
    assert r2.status == "published" and r2.previous_generation_id == r1.generation_id


def test_crash_after_publish_is_reconciled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p, data = _prepared(tmp_path)
    t1 = ts(24 * 12)
    ingest_until(p, data, t1)  # type: ignore[arg-type]
    monkeypatch.setenv("FEATUREOPS_FAILPOINTS", "materialize.after_publish:raise")
    with pytest.raises(SimulatedCrash):
        p.materializer.materialize(FSV)
    gen = p.online.current(FSV)
    assert gen is not None
    assert p.registry.get_status("generation", gen.generation_id) == "staged"
    assert p.materializer.reconcile(FSV)["registry_status_fixed"] == [gen.generation_id]
    assert p.registry.get_status("generation", gen.generation_id) == "published"


def test_concurrent_reader_sees_one_generation_per_request(tmp_path: Path) -> None:
    p, data = _prepared(tmp_path)
    t1, t2 = ts(24 * 12), ts(24 * 20)
    ingest_until(p, data, t1)  # type: ignore[arg-type]
    p.materializer.materialize(FSV)
    keys = _all_keys(p)
    ingest_until(p, data, t2)  # type: ignore[arg-type]
    expected: dict[str, dict[str, object]] = {}
    seen: list[tuple[str, tuple[object, ...]]] = []
    stop = threading.Event()
    errors: list[BaseException] = []

    def reader() -> None:
        store = SQLiteOnlineStore(p.ws.online_path)
        try:
            while not stop.is_set():
                res = store.get_features(keys, FSV)
                snapshot = tuple(tuple(sorted((r.values or {}).items())) for r in res.records)
                seen.append((res.generation.generation_id, snapshot))
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    th = threading.Thread(target=reader)
    th.start()
    p.materializer.write_batch = 7
    p.materializer.materialize(FSV)
    stop.set()
    th.join()
    assert not errors and seen
    for gen in p.online.list_generations(FSV):
        res = p.online.get_features(keys, FSV, gen.generation_id)
        expected[gen.generation_id] = {
            "v": tuple(tuple(sorted((r.values or {}).items())) for r in res.records)
        }
    # every request returned exactly the rows of the generation it pinned
    assert all(snap == expected[g]["v"] for g, snap in seen)


def test_buggy_materialization_is_caught_by_parity(tmp_path: Path) -> None:
    """Write a generation computed with revised (non point-in-time) semantics."""
    p, data = _prepared(tmp_path)
    t1 = ts(24 * 13)
    ingest_until(p, data, t1)  # type: ignore[arg-type]
    good = p.materializer.materialize(FSV)
    ingest_until(p, data, ts(24 * 23))  # type: ignore[arg-type]
    reg = p.features.get(FSV)
    fs = reg.definition
    keys = _all_keys(p)
    entity = p.repo().sources["customer_events"].entity
    gen = p.online.get_generation(good.generation_id)
    head = p.snapshots.head("customer_events")
    assert head is not None
    # bug: uses the latest snapshot and ignores availability (late uploads, corrections)
    obs = pa.table(
        {
            "observation_id": pa.array(keys),
            "customer_id": pa.array([k.split(":", 1)[1] for k in keys]),
            "prediction_time": pa.array(
                [dt.datetime.fromisoformat(gen.as_of.replace("Z", "+00:00"))] * len(keys),
                pa.timestamp("us", tz="UTC"),
            ),
        }
    )
    buggy = p.retriever.get_historical_features(
        obs, reg, {"customer_events": head}, CutoffPolicy("as_revised")
    ).table
    rows = [
        (str(r["observation_id"]), encode_payload([r[n] for n in fs.feature_names], None))
        for r in buggy.to_pylist()
    ]
    bug_id = "gen_buggybuggybuggy0"
    p.online.begin_generation(
        bug_id, FSV, reg.fingerprint, gen.as_of, {**gen.manifest, "generation_id": bug_id}
    )
    p.online.write_batch(bug_id, rows)
    p.online.publish(
        bug_id, expected_rows=len(rows), expected_checksum=rows_checksum(rows), allow_backwards=True
    )
    report = check_parity(p.retriever, p.online, reg, entity, keys, p.online.get_generation(bug_id))
    assert not report.passed and report.mismatches > 0
    assert check_parity(p.retriever, p.online, reg, entity, keys, gen).passed


def test_freshness_is_reported_relative_to_request_time(tmp_path: Path) -> None:
    p, data = _prepared(tmp_path)
    t1 = ts(24 * 12)
    ingest_until(p, data, t1)  # type: ignore[arg-type]
    p.materializer.materialize(FSV)
    gen = p.online.current(FSV)
    assert gen is not None
    ttl_s = 36 * 3600
    as_of = dt.datetime.fromisoformat(gen.as_of.replace("Z", "+00:00"))
    assert generation_age_seconds(gen, as_of + dt.timedelta(hours=35)) <= ttl_s
    assert generation_age_seconds(gen, as_of + dt.timedelta(hours=37)) > ttl_s


def test_as_of_is_bounded_by_the_availability_watermark(tmp_path: Path) -> None:
    p, data = _prepared(tmp_path)
    t1 = ts(24 * 12 + 6)  # 06:00, six hours after the last complete day
    s1 = ingest_until(p, data, t1)  # type: ignore[arg-type]
    assert s1 is not None
    snap = p.snapshots.get_snapshot(s1)
    assert snap.watermark == ts(24 * 12) and snap.manifest["watermark_source"] == "declared"
    with pytest.raises(InvalidInputError) as exc:
        p.materializer.materialize(FSV, t1)
    assert exc.value.details["reason"] == "as_of_beyond_watermark"
    rep = p.materializer.materialize(FSV)
    assert rep.as_of == iso(snap.watermark)
    gen = p.online.get_generation(rep.generation_id)
    assert gen.manifest["source_watermark"] == iso(snap.watermark)
    assert gen.manifest["watermark_lag_seconds"] == 6 * 3600
    earlier = p.materializer.materialize(FSV, ts(24 * 11), allow_backwards=True)
    assert earlier.status == "published"


def test_generation_matches_offline_retrieval_under_later_snapshots(tmp_path: Path) -> None:
    """Watermark invariant: values at as_of <= W never change as later batches land."""
    p, data = _prepared(tmp_path)
    ingest_until(p, data, ts(24 * 12 + 6))  # type: ignore[arg-type]
    g1 = p.materializer.materialize(FSV)
    gen = p.online.get_generation(g1.generation_id)
    later = ingest_until(p, data, ts(24 * 20))  # type: ignore[arg-type]
    assert later is not None and later != g1.snapshot_id
    assert p.snapshots.get_snapshot(later).manifest["late_rows"] == 0
    reg = p.features.get(FSV)
    fs = reg.definition
    keys = _all_keys(p)
    as_of = dt.datetime.fromisoformat(gen.as_of.replace("Z", "+00:00"))
    obs = pa.table(
        {
            "observation_id": pa.array(keys),
            "customer_id": pa.array([k.split(":", 1)[1] for k in keys]),
            "prediction_time": pa.array([as_of] * len(keys), pa.timestamp("us", tz="UTC")),
        }
    )
    offline = p.retriever.get_historical_features(
        obs, reg, {"customer_events": later}, CutoffPolicy("as_known")
    ).table.to_pylist()
    online = {
        r.entity_key: r.values for r in p.online.get_features(keys, FSV, g1.generation_id).records
    }
    mismatches = [
        (row["observation_id"], n)
        for row in offline
        for n in fs.feature_names
        if not values_equal(row[n], (online[row["observation_id"]] or {}).get(n))
    ]
    assert not mismatches, mismatches[:10]
