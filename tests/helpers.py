"""Shared small test fixtures (no randomness unless seeded explicitly)."""

from __future__ import annotations

import datetime as dt

import pyarrow as pa

from featureops.contracts.entities import EntityDef, KeyField
from featureops.contracts.schema import TS_TYPE, FieldSpec, SourceSchema

T0 = dt.datetime(2026, 1, 1, tzinfo=dt.UTC)


def ts(hours: float) -> dt.datetime:
    return T0 + dt.timedelta(hours=hours)


def customer_entity() -> EntityDef:
    return EntityDef(name="customer", keys=(KeyField(name="customer_id", dtype="string"),))


def events_schema() -> SourceSchema:
    return SourceSchema(
        source_id="customer_events",
        entity=customer_entity(),
        fields=(
            FieldSpec(
                name="event_type",
                dtype="string",
                nullable=False,
                categories=("view", "cart", "purchase"),
            ),
            FieldSpec(name="amount", dtype="float64", min_value=0.0, max_value=100000.0),
            FieldSpec(name="channel", dtype="string", categories=("web", "app", "store")),
        ),
    )


def events_table(rows: list[dict[str, object]]) -> pa.Table:
    cols: dict[str, list[object]] = {
        k: [r.get(k) for r in rows]
        for k in [
            "event_id",
            "revision",
            "customer_id",
            "event_time",
            "available_at",
            "event_type",
            "amount",
            "channel",
        ]
    }
    return pa.table(
        {
            "event_id": pa.array(cols["event_id"], pa.string()),
            "revision": pa.array([0 if v is None else v for v in cols["revision"]], pa.int64()),
            "customer_id": pa.array(cols["customer_id"], pa.string()),
            "event_time": pa.array(cols["event_time"], TS_TYPE),
            "available_at": pa.array(cols["available_at"], TS_TYPE),
            "event_type": pa.array(cols["event_type"], pa.string()),
            "amount": pa.array(cols["amount"], pa.float64()),
            "channel": pa.array(cols["channel"], pa.string()),
        }
    )


def ev(
    eid: str,
    cust: str,
    et: float,
    av: float | None = None,
    *,
    rev: int = 0,
    etype: str = "purchase",
    amount: float | None = 10.0,
    channel: str | None = "web",
) -> dict[str, object]:
    return {
        "event_id": eid,
        "revision": rev,
        "customer_id": cust,
        "event_time": ts(et),
        "available_at": ts(et if av is None else av),
        "event_type": etype,
        "amount": amount,
        "channel": channel,
    }
