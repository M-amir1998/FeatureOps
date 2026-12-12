"""Release-blocking point-in-time correctness tests.

SQL retrieval is compared to the independent Python oracle on hand-written
cases and on randomized fixtures drawn from a coarse hourly grid, so that
equality at ``t``, ``t - window`` and ``cutoff`` and same-timestamp ties
actually occur.
"""

from __future__ import annotations

import datetime as dt
import random
from pathlib import Path
from typing import Any

import pyarrow as pa
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from featureops.contracts.features import FeatureSetDef
from featureops.contracts.schema import TS_TYPE
from featureops.offline.audit import audit_point_in_time
from featureops.offline.historical import CutoffPolicy, HistoricalRetriever
from featureops.offline.oracle import oracle_features, values_equal
from featureops.registry.features import FeatureRegistry, RegisteredFeatureSet
from tests.conftest import Env, make_env
from tests.helpers import ev, events_schema, events_table, ts

CATS = ("view", "cart", "purchase")
CHANNELS = ("web", "app", "store")


def _f(name: str, transform: str, window: str | None = "24h", **kw: Any) -> dict[str, Any]:
    d: dict[str, Any] = {"name": name, "transform": transform, **kw}
    if window is not None:
        d["window"] = window
    return d


def oracle_fs(window_upper: str = "inclusive") -> FeatureSetDef:
    purchase = [{"field": "event_type", "op": "eq", "value": "purchase"}]
    return FeatureSetDef.model_validate(
        {
            "name": "fx",
            "version": 1,
            "entity": "customer",
            "source": "customer_events",
            "window_upper": window_upper,
            "features": [
                _f("cnt_24h", "count", dtype="int64"),
                _f("purch_cnt_24h", "count", filters=purchase, dtype="int64"),
                _f("sum_amt_48h", "sum", "48h", field="amount", dtype="float64"),
                _f("mean_amt_24h", "mean", field="amount", dtype="float64"),
                _f(
                    "min_amt_24h",
                    "min",
                    field="amount",
                    dtype="float64",
                    filters=[{"field": "event_type", "op": "in", "value": ["cart", "purchase"]}],
                ),
                _f("max_amt_24h", "max", field="amount", dtype="float64"),
                _f(
                    "latest_channel_48h",
                    "latest",
                    "48h",
                    field="channel",
                    dtype="string",
                    missing={"policy": "default", "value": "none"},
                ),
                _f("latest_amount_48h", "latest", "48h", field="amount", dtype="float64"),
                _f("recency_h_48h", "recency", "48h", unit="h", dtype="float64"),
                _f(
                    "recency_purchase_m",
                    "recency",
                    "48h",
                    unit="m",
                    filters=purchase,
                    dtype="float64",
                ),
                _f("distinct_ch_48h", "distinct_count", "48h", field="channel", dtype="int64"),
                _f(
                    "nonnull_amt_cnt",
                    "count",
                    filters=[{"field": "amount", "op": "not_null"}],
                    dtype="int64",
                ),
                _f(
                    "big_amt_cnt",
                    "count",
                    "48h",
                    filters=[{"field": "amount", "op": "gt", "value": 50}],
                    dtype="int64",
                ),
                _f(
                    "nonweb_cnt",
                    "count",
                    filters=[{"field": "channel", "op": "ne", "value": "web"}],
                    dtype="int64",
                ),
                _f(
                    "null_channel_cnt",
                    "count",
                    filters=[{"field": "channel", "op": "is_null"}],
                    dtype="int64",
                ),
                _f(
                    "ratio_p_c", "ratio", None, inputs=["purch_cnt_24h", "cnt_24h"], dtype="float64"
                ),
                _f(
                    "ratio_zero",
                    "ratio",
                    None,
                    inputs=["purch_cnt_24h", "nonweb_cnt"],
                    zero_denominator="zero",
                    dtype="float64",
                ),
                _f(
                    "mean_view_amt",
                    "mean",
                    field="amount",
                    dtype="float64",
                    filters=[{"field": "event_type", "op": "eq", "value": "view"}],
                    missing={"policy": "default", "value": -1.0},
                ),
            ],
        }
    )


def _register(env: Env, fs: FeatureSetDef) -> RegisteredFeatureSet:
    return FeatureRegistry(env.registry).register(fs, events_schema())


def _obs_table(rows: list[dict[str, Any]]) -> pa.Table:
    return pa.table(
        {
            "observation_id": pa.array([r["observation_id"] for r in rows], pa.string()),
            "customer_id": pa.array([r["customer_id"] for r in rows], pa.string()),
            "prediction_time": pa.array([r["prediction_time"] for r in rows], TS_TYPE),
            "cutoff_time": pa.array(
                [r.get("cutoff_time") or r["prediction_time"] for r in rows], TS_TYPE
            ),
        }
    )


def _retrieve(
    env: Env,
    reg: RegisteredFeatureSet,
    obs: list[dict[str, Any]],
    snap: str,
    mode: str = "as_known",
) -> list[dict[str, Any]]:
    retriever = HistoricalRetriever(env.snapshots, env.snapshots.duck_settings)
    res = retriever.get_historical_features(
        _obs_table(obs),
        reg,
        {"customer_events": snap},
        CutoffPolicy(mode=mode),  # type: ignore[arg-type]
    )
    return res.table.to_pylist()


def _compare(sql_rows: list[dict[str, Any]], oracle_rows: list[dict[str, Any]]) -> list[str]:
    diffs = []
    assert len(sql_rows) == len(oracle_rows)
    for s, o in zip(sql_rows, oracle_rows, strict=True):
        assert s["observation_id"] == o["observation_id"]
        for key, ov in o.items():
            if not values_equal(s[key], ov):
                diffs.append(f"{o['observation_id']}.{key}: sql={s[key]!r} oracle={ov!r}")
    return diffs


# ---------------------------------------------------------------- hand-written cases
HAND_EVENTS = [
    ev("e1", "c1", 10, amount=10.0),
    ev("e2", "c1", 20, amount=20.0),
    ev("e3", "c1", 30, av=31, amount=30.0),  # delayed availability
    ev("e4", "c1", 40, amount=40.0),  # future for observations before 40h
    ev("e1", "c1", 10, av=33, rev=1, amount=15.0),  # correction known from 33h
]


def _hand_fs(window_upper: str = "inclusive") -> FeatureSetDef:
    return FeatureSetDef.model_validate(
        {
            "name": "hand",
            "version": 1,
            "entity": "customer",
            "source": "customer_events",
            "window_upper": window_upper,
            "features": [
                _f("cnt_24h", "count", dtype="int64"),
                _f("latest_amount", "latest", "48h", field="amount", dtype="float64"),
                _f("sum_48h", "sum", "48h", field="amount", dtype="float64"),
            ],
        }
    )


def test_hand_written_temporal_semantics(env: Env) -> None:
    snap = env.snapshots.ingest(events_schema(), events_table(HAND_EVENTS)).snapshot_id
    assert snap is not None
    reg = _register(env, _hand_fs())
    obs = [
        {"observation_id": "o1", "customer_id": "c1", "prediction_time": ts(30)},
        {"observation_id": "o2", "customer_id": "c1", "prediction_time": ts(35)},
        {"observation_id": "o3", "customer_id": "c1", "prediction_time": ts(34)},
        {"observation_id": "o4", "customer_id": "c1", "prediction_time": ts(40)},
        {"observation_id": "o5", "customer_id": "nobody", "prediction_time": ts(40)},
        {"observation_id": "o6", "customer_id": "c1", "prediction_time": ts(35)},
        {
            "observation_id": "o7",
            "customer_id": "c1",
            "prediction_time": ts(35),
            "cutoff_time": ts(30),
        },
    ]
    got = {r["observation_id"]: r for r in _retrieve(env, reg, obs, snap)}
    # o1: e3 not yet available, e4 in the future, e1 correction not yet known
    assert (got["o1"]["cnt_24h"], got["o1"]["latest_amount"], got["o1"]["sum_48h"]) == (
        2,
        20.0,
        30.0,
    )
    # o2: correction of e1 known (15), e3 available; e1 at 10h outside (11h, 35h]
    assert (got["o2"]["cnt_24h"], got["o2"]["latest_amount"], got["o2"]["sum_48h"]) == (
        2,
        30.0,
        65.0,
    )
    # o3: lower bound exclusive - e1 at exactly t-24h=10h is excluded
    assert got["o3"]["cnt_24h"] == 2
    # o4: upper bound inclusive - e4 at exactly t counts
    assert got["o4"]["cnt_24h"] == 3 and got["o4"]["latest_amount"] == 40.0
    # o5: unknown entity keeps its row with empty-window semantics
    assert (got["o5"]["cnt_24h"], got["o5"]["latest_amount"], got["o5"]["sum_48h"]) == (
        0,
        None,
        0.0,
    )
    # o6 duplicates o2's entity/time under a different observation id
    assert {k: v for k, v in got["o6"].items() if k != "observation_id"} == {
        k: v for k, v in got["o2"].items() if k != "observation_id"
    }
    # o7: cutoff 30h < prediction 35h - only knowledge as of 30h
    assert (got["o7"]["cnt_24h"], got["o7"]["latest_amount"]) == (1, 20.0)
    assert [r["observation_id"] for r in _retrieve(env, reg, obs, snap)] == [
        o["observation_id"] for o in obs
    ]


def test_exclusive_upper_bound(env: Env) -> None:
    snap = env.snapshots.ingest(events_schema(), events_table(HAND_EVENTS)).snapshot_id
    assert snap is not None
    reg = _register(env, _hand_fs("exclusive"))
    got = _retrieve(
        env, reg, [{"observation_id": "o4", "customer_id": "c1", "prediction_time": ts(40)}], snap
    )
    assert got[0]["cnt_24h"] == 2 and got[0]["latest_amount"] == 30.0


def test_correction_moving_event_out_of_window(env: Env) -> None:
    rows = [ev("e1", "c1", 20, amount=5.0), ev("e1", "c1", -2, av=25, rev=1, amount=5.0)]
    snap = env.snapshots.ingest(events_schema(), events_table(rows)).snapshot_id
    assert snap is not None
    reg = _register(env, _hand_fs())
    obs = [
        {"observation_id": "before", "customer_id": "c1", "prediction_time": ts(24)},
        {"observation_id": "after", "customer_id": "c1", "prediction_time": ts(30)},
    ]
    got = {r["observation_id"]: r["cnt_24h"] for r in _retrieve(env, reg, obs, snap)}
    # before the correction is known the original counts; afterwards the event moved
    # to -2h, outside (6h, 30h], and the original revision must not resurface
    assert got == {"before": 1, "after": 0}
    revised = {
        r["observation_id"]: r["cnt_24h"] for r in _retrieve(env, reg, obs, snap, mode="as_revised")
    }
    assert revised == {"before": 0, "after": 0}


def test_correction_into_a_pruned_month_file_is_still_visible(env: Env) -> None:
    """The correction moves the event to December (another Parquet file).

    File pruning by event time must not hide the higher revision: the
    superseded January revision would otherwise be counted again.
    """
    rows = [ev("e1", "c1", 20, amount=5.0), ev("e1", "c1", -30, av=25, rev=1, amount=5.0)]
    snap = env.snapshots.ingest(events_schema(), events_table(rows)).snapshot_id
    assert snap is not None
    assert len(env.snapshots.get_snapshot(snap).files) == 2  # Dec + Jan partitions
    reg = _register(env, _hand_fs())
    obs = [
        {"observation_id": "before", "customer_id": "c1", "prediction_time": ts(24)},
        {"observation_id": "after", "customer_id": "c1", "prediction_time": ts(30)},
    ]
    got = {r["observation_id"]: r["cnt_24h"] for r in _retrieve(env, reg, obs, snap)}
    assert got == {"before": 1, "after": 0}
    for o in obs:  # one observation per batch -> maximal pruning
        (row,) = _retrieve(env, reg, [o], snap)
        assert row["cnt_24h"] == got[o["observation_id"]]


# ---------------------------------------------------------------- randomized grid
def random_case(seed: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rnd = random.Random(seed)
    events: list[dict[str, Any]] = []
    n = rnd.randint(4, 36)
    for i in range(n):
        et = rnd.randint(-30, 48)  # straddles the Dec/Jan month (= Parquet file) boundary
        lag = rnd.choice([0, 0, 0, 1, 3, 12, 30])
        etype = rnd.choice(CATS)
        amount = None if rnd.random() < 0.2 else float(rnd.choice([0, 10, 25, 50, 75, 100]))
        channel = None if rnd.random() < 0.2 else rnd.choice(CHANNELS)
        cust = rnd.choice(["c1", "c2", "c3", "c4"])
        eid = f"e{i:02d}"
        events.append(ev(eid, cust, et, av=et + lag, etype=etype, amount=amount, channel=channel))
        rev_av = et + lag
        rev_et = et
        for rev in (1, 2):
            if rnd.random() < 0.25:
                rev_et = max(-40, rev_et + rnd.choice([-36, -6, -1, 0, 0, 1, 6, 30]))
                rev_av = max(rev_av, rev_et) + rnd.choice([0, 2, 10, 24])
                amount = None if rnd.random() < 0.2 else float(rnd.choice([5, 10, 60, 90]))
                events.append(
                    ev(
                        eid,
                        cust,
                        rev_et,
                        av=rev_av,
                        rev=rev,
                        etype=etype,
                        amount=amount,
                        channel=channel,
                    )
                )
    obs = []
    for j in range(rnd.randint(3, 14)):
        t = rnd.randint(0, 60)
        k = t - rnd.choice([0, 0, 0, 1, 6])
        obs.append(
            {
                "observation_id": f"o{j:02d}",
                "customer_id": rnd.choice(["c1", "c2", "c3", "c4", "c5"]),
                "prediction_time": ts(t),
                "cutoff_time": ts(k),
            }
        )
    return events, obs


@pytest.mark.parametrize("window_upper", ["inclusive", "exclusive"])
@pytest.mark.parametrize("mode", ["as_known", "as_revised"])
def test_sql_matches_oracle_on_random_grid_cases(
    tmp_path: Path, window_upper: str, mode: str
) -> None:
    fs = oracle_fs(window_upper)
    failures: list[str] = []
    for seed in range(20):
        env = make_env(tmp_path / f"{mode}-{window_upper}-{seed}")
        events, obs = random_case(seed)
        snap = ingest_in_batches(env, events, seed)
        reg = _register(env, fs)
        stored = env.snapshots.read_table(snap).to_pylist()
        expected = oracle_features(stored, obs, fs, ("customer_id",), mode=mode)
        sql_rows = _retrieve(env, reg, obs, snap, mode=mode)
        failures += [f"seed={seed} {d}" for d in _compare(sql_rows, expected)]
        # one observation per retrieval batch: file pruning is as aggressive as it gets
        each = [_retrieve(env, reg, [o], snap, mode=mode)[0] for o in obs]
        failures += [f"seed={seed} single {d}" for d in _compare(each, expected)]
    assert not failures, "\n".join(failures[:30])


def ingest_in_batches(env: Env, events: list[dict[str, Any]], seed: int) -> str:
    """Ingest a case in 1-3 batches, so revisions live in different segments/files."""
    rnd = random.Random(seed * 7919 + 1)
    k = rnd.randint(1, 3)
    parts: list[list[dict[str, Any]]] = [[] for _ in range(k)]
    for e in events:
        parts[rnd.randrange(k)].append(e)
    snap: str | None = None
    for part in parts:
        if part:
            snap = env.snapshots.ingest(events_schema(), events_table(part)).snapshot_id
    assert snap is not None
    return snap


@settings(derandomize=True, deadline=None, max_examples=15)
@given(seed=st.integers(0, 10_000), shuffle_seed=st.integers(0, 10_000))
def test_row_order_invariance(
    tmp_path_factory: pytest.TempPathFactory, seed: int, shuffle_seed: int
) -> None:
    events, obs = random_case(seed)
    fs = oracle_fs()
    a = make_env(tmp_path_factory.mktemp("a"))
    b = make_env(tmp_path_factory.mktemp("b"))
    shuffled_events, shuffled_obs = events[:], obs[:]
    random.Random(shuffle_seed).shuffle(shuffled_events)
    random.Random(shuffle_seed + 1).shuffle(shuffled_obs)
    sa = a.snapshots.ingest(events_schema(), events_table(events)).snapshot_id
    sb = b.snapshots.ingest(events_schema(), events_table(shuffled_events)).snapshot_id
    assert sa == sb and sa is not None
    ra = {r["observation_id"]: r for r in _retrieve(a, _register(a, fs), obs, sa)}
    rb = {r["observation_id"]: r for r in _retrieve(b, _register(b, fs), shuffled_obs, sb)}
    assert ra == rb


# ---------------------------------------------------------------- mutation / reproducibility
def test_appending_future_and_unavailable_events_does_not_change_history(env: Env) -> None:
    events, obs = random_case(7)
    fs = oracle_fs()
    s1 = env.snapshots.ingest(events_schema(), events_table(events)).snapshot_id
    assert s1 is not None
    reg = _register(env, fs)
    before = _retrieve(env, reg, obs, s1)
    max_t = max(o["prediction_time"] for o in obs)
    max_hours = (max_t - ts(0)) / dt.timedelta(hours=1)
    later = [
        ev("f1", "c1", max_hours + 1),  # strictly after every prediction time
        ev("f2", "c2", 5, av=max_hours + 2),  # old event time, unavailable at every cutoff
        ev(
            "e00",
            "c1" if events[0]["customer_id"] == "c1" else str(events[0]["customer_id"]),
            0,
            av=max_hours + 3,
            rev=9,
            amount=1.0,
        ),  # correction known only after all cutoffs
    ]
    later[2]["customer_id"] = events[0]["customer_id"]
    later[2]["event_time"] = events[0]["event_time"]
    r2 = env.snapshots.ingest(events_schema(), events_table(later))
    assert r2.status == "published" and r2.new_rows == 3
    assert _retrieve(env, reg, obs, str(r2.snapshot_id)) == before
    assert _retrieve(env, reg, obs, s1) == before  # pinned old snapshot reproduces


def test_negative_control_latest_values_join_is_caught(env: Env) -> None:
    """A classic bug: joining *current* feature values onto historical labels."""
    events, obs = random_case(3)
    events += [ev("late1", "c1", 50, etype="purchase"), ev("late2", "c2", 52, etype="purchase")]
    obs = [dict(o, prediction_time=ts(20), cutoff_time=ts(20)) for o in obs]
    fs = oracle_fs()
    snap = env.snapshots.ingest(events_schema(), events_table(events)).snapshot_id
    assert snap is not None
    reg = _register(env, fs)
    now = ts(53)  # 'today': just after the latest event
    leaky_obs = [dict(o, prediction_time=now, cutoff_time=now) for o in obs]
    retriever = HistoricalRetriever(env.snapshots, env.snapshots.duck_settings)
    leaky = retriever.get_historical_features(
        _obs_table(leaky_obs), reg, {"customer_events": snap}
    ).table
    # the buggy pipeline keeps the original prediction/cutoff times on the rows
    leaky = leaky.set_column(
        leaky.column_names.index("prediction_time"),
        "prediction_time",
        _obs_table(obs).column("prediction_time"),
    )
    leaky = leaky.set_column(
        leaky.column_names.index("cutoff_time"),
        "cutoff_time",
        _obs_table(obs).column("cutoff_time"),
    )
    expected = oracle_features(
        env.snapshots.read_table(snap).to_pylist(), obs, fs, ("customer_id",)
    )
    assert _compare(leaky.to_pylist(), expected), "leaky join should disagree with oracle"
    audit = audit_point_in_time(leaky, ["fx"])
    assert not audit["passed"] and audit["feature_sets"]["fx"]["rows_with_future_events"] > 0
    correct = retriever.get_historical_features(
        _obs_table(obs), reg, {"customer_events": snap}
    ).table
    assert audit_point_in_time(correct, ["fx"])["passed"]


def test_rejects_ambiguous_and_unpinned_requests(env: Env) -> None:
    snap = env.snapshots.ingest(events_schema(), events_table(HAND_EVENTS)).snapshot_id
    reg = _register(env, _hand_fs())
    retriever = HistoricalRetriever(env.snapshots, env.snapshots.duck_settings)
    obs = _obs_table([{"observation_id": "o", "customer_id": "c1", "prediction_time": ts(5)}])
    from featureops.errors import InvalidInputError

    with pytest.raises(InvalidInputError):
        retriever.get_historical_features(obs, [reg, reg], {"customer_events": str(snap)})
    with pytest.raises(InvalidInputError):
        retriever.get_historical_features(obs, reg, {})
