from __future__ import annotations

import datetime as dt

import pyarrow as pa
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from featureops.contracts.entities import (
    EntityDef,
    KeyField,
    decode_entity_key,
    encode_entity_key,
)
from featureops.contracts.events import row_content_hash, validate_events
from featureops.contracts.observations import validate_observations
from featureops.contracts.schema import TS_TYPE, FieldSpec
from featureops.errors import InvalidInputError, SchemaError
from tests.helpers import customer_entity, ev, events_schema, events_table, ts

COMPOSITE = EntityDef(
    name="store_item",
    keys=(KeyField(name="store", dtype="string"), KeyField(name="item", dtype="int64")),
)
key_text = st.text(
    alphabet=st.characters(min_codepoint=32, max_codepoint=0x2FFF, exclude_categories=("Cs",)),
    min_size=1,
    max_size=20,
).filter(str.isprintable)


@settings(derandomize=True, deadline=None, max_examples=200)
@given(
    a=st.tuples(key_text, st.integers(-(2**63), 2**63 - 1)),
    b=st.tuples(key_text, st.integers(-(2**63), 2**63 - 1)),
)
def test_composite_encoding_roundtrip_and_injective(a: tuple[str, int], b: tuple[str, int]) -> None:
    ea, eb = encode_entity_key(COMPOSITE, a), encode_entity_key(COMPOSITE, b)
    assert decode_entity_key(COMPOSITE, ea) == a
    assert (ea == eb) == (a == b)


def test_encoding_distinguishes_types_and_boundaries() -> None:
    two_str = EntityDef(name="x", keys=(KeyField(name="a"), KeyField(name="b")))
    assert encode_entity_key(two_str, ["a|s1:b", "c"]) != encode_entity_key(
        two_str, ["a", "b|s1:c"]
    )
    one_int = EntityDef(name="y", keys=(KeyField(name="a", dtype="int64"),))
    one_str = EntityDef(name="y", keys=(KeyField(name="a", dtype="string"),))
    assert encode_entity_key(one_int, [42]) != encode_entity_key(one_str, ["42"])


@pytest.mark.parametrize("bad", [[None], [""], [True], ["x" * 200]])
def test_invalid_keys(bad: list[object]) -> None:
    with pytest.raises(InvalidInputError):
        encode_entity_key(customer_entity(), bad)
    with pytest.raises(InvalidInputError):
        encode_entity_key(COMPOSITE, ["s", True])


def test_schema_rejects_reserved_and_duplicate_names() -> None:
    with pytest.raises(ValueError):
        FieldSpec(name="event_time", dtype="string")
    with pytest.raises(ValueError):
        FieldSpec(name="x", dtype="int64", categories=("a",))
    schema = events_schema()
    assert schema.arrow_schema().field("event_time").type == TS_TYPE
    assert schema.fingerprint() == events_schema().fingerprint()


def _obs(**overrides: object) -> pa.Table:
    data: dict[str, object] = {
        "observation_id": ["o1", "o2"],
        "customer_id": ["c1", "c1"],
        "prediction_time": pa.array([ts(10), ts(10)], TS_TYPE),
    }
    data.update(overrides)
    return pa.table(data)


def test_observations_default_cutoff_and_duplicates_allowed_with_distinct_ids() -> None:
    out = validate_observations(_obs(), customer_entity())
    assert out.column("cutoff_time").to_pylist() == out.column("prediction_time").to_pylist()


def test_observations_reject_naive_late_cutoff_and_duplicate_ids() -> None:
    naive = pa.array([dt.datetime(2026, 1, 1), dt.datetime(2026, 1, 1)], pa.timestamp("us"))
    with pytest.raises(SchemaError):
        validate_observations(_obs(prediction_time=naive), customer_entity())
    with pytest.raises(SchemaError):
        validate_observations(
            _obs(cutoff_time=pa.array([ts(11), ts(9)], TS_TYPE)), customer_entity()
        )
    with pytest.raises(SchemaError):
        validate_observations(_obs(observation_id=["o1", "o1"]), customer_entity())


def test_observations_normalize_non_utc_offsets() -> None:
    berlin = pa.array([ts(10), ts(10)], pa.timestamp("us", tz="Europe/Berlin"))
    out = validate_observations(_obs(prediction_time=berlin), customer_entity())
    assert out.column("prediction_time").type == TS_TYPE
    assert out.column("prediction_time")[0].as_py() == ts(10)


def test_event_validation_reason_codes() -> None:
    rows = [
        ev("ok1", "c1", 1),
        ev("bad id!", "c1", 1),
        ev("e2", "c1", 5, av=4),  # available before event time
        ev("e3", "c1", 1, av=1000),  # available after ingestion horizon
        ev("e4", "c1", 1, amount=-5.0),
        ev("e5", "c1", 1, etype="refund"),
        ev("e6", "c1", 1, amount=float("nan")),
    ]
    res = validate_events(events_table(rows), events_schema(), ingested_at=ts(100))
    assert res.n_accepted == 1
    assert res.reason_counts == {
        "bad_event_id": 1,
        "available_before_event": 1,
        "available_in_future": 1,
        "out_of_range_amount": 1,
        "unknown_category_event_type": 1,
        "non_finite_amount": 1,
    }


def test_event_validation_duplicates() -> None:
    rows = [ev("a", "c1", 1), ev("a", "c1", 1), ev("b", "c1", 1), ev("b", "c1", 1, amount=99.0)]
    res = validate_events(events_table(rows), events_schema(), ingested_at=ts(100))
    assert res.n_accepted == 1 and res.duplicate_identical == 1
    assert res.reason_counts == {"conflicting_duplicate_in_batch": 2}


def test_content_hash_ignores_ingested_at() -> None:
    t = events_table([ev("a", "c1", 1)])
    r1 = validate_events(t, events_schema(), ingested_at=ts(100)).accepted
    r2 = validate_events(t, events_schema(), ingested_at=ts(200)).accepted
    assert r1.column("content_hash").to_pylist() == r2.column("content_hash").to_pylist()
    row = r1.to_pylist()[0]
    row2 = dict(row, amount=11.0)
    assert row_content_hash(row, events_schema()) != row_content_hash(row2, events_schema())


def test_event_validation_rejects_undeclared_columns() -> None:
    t = events_table([ev("a", "c1", 1)]).append_column("secret", pa.array(["x"]))
    with pytest.raises(SchemaError):
        validate_events(t, events_schema(), ingested_at=ts(100))
