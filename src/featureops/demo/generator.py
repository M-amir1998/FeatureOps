"""Deterministic synthetic e-commerce activity domain (all data is synthetic).

Task: predict whether a synthetic customer places an order in the 24 hours
after a prediction time, using only activity known at that time.

Generative story
----------------
* Each customer has a latent propensity ``lam`` (log-normal), a spend level,
  a preferred channel, and a two-state activity regime (active/dormant) that
  switches day to day (Markov chain). Recent activity therefore predicts
  near-future purchases better than long-run averages.
* Per day: views ~ Poisson(rate), carts ~ Binomial(views, p_cart),
  purchases ~ Binomial(carts, p_purchase).
* Availability: ``store`` channel events are uploaded in a nightly batch
  (available next day ~02:00 UTC); a fraction of other events arrive late
  (1-30h); the rest within minutes.
* Corrections: some purchases receive revision 1 (partial refund amount) and
  a few receive a timestamp correction, both available later.
* Invalid rows are injected at a small rate to exercise quarantine.
* Labels are computed from final purchase event times in ``(t, t+24h]`` and
  become available ``label_delay`` after the label window closes.
* Optional drift after ``drift.start_day``: amount shift, channel mix shift,
  and higher channel missingness.
* Ingestion: one batch per day ``D`` holding every event with
  ``available_at`` in ``(D - 1 day, D]``, ingested at ``D + 5 min`` with the
  declared availability watermark ``D``.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import asdict, dataclass, field
from typing import Any, NamedTuple

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from featureops.contracts.entities import EntityDef, KeyField
from featureops.contracts.schema import TS_TYPE, FieldSpec, SourceSchema

GENERATOR_VERSION = "1.0"
CHANNELS = ("web", "app", "store")
EVENT_TYPES = ("view", "cart", "purchase")
_HOUR_W = np.array(
    [
        1,
        0.6,
        0.4,
        0.3,
        0.3,
        0.4,
        0.8,
        1.2,
        1.6,
        2.0,
        2.2,
        2.4,
        2.6,
        2.4,
        2.2,
        2.1,
        2.2,
        2.5,
        2.9,
        3.2,
        3.3,
        2.9,
        2.2,
        1.5,
    ],
    dtype=float,
)
_HOUR_P = _HOUR_W / _HOUR_W.sum()
US_PER_S = 1_000_000


@dataclass(frozen=True)
class DriftConfig:
    start_day: int
    amount_mult: float = 1.6
    app_share: float = 0.65
    channel_null_rate: float = 0.12


@dataclass(frozen=True)
class ScenarioConfig:
    n_customers: int = 1000
    days: int = 42
    start: str = "2026-01-05T00:00:00+00:00"
    seed: int = 20261212
    base_view_rate: float = 0.7
    cart_prob: float = 0.30
    purchase_prob: float = 0.45
    active_mult: float = 2.4
    dormant_mult: float = 0.2
    p_active_to_dormant: float = 0.18
    p_dormant_to_active: float = 0.12
    late_fraction: float = 0.06
    correction_rate: float = 0.04
    time_correction_rate: float = 0.01
    invalid_rate: float = 0.002
    null_amount_rate: float = 0.02
    null_channel_rate: float = 0.01
    obs_fraction: float = 0.30
    obs_start_day: int = 7
    prediction_hour: int = 18
    label_horizon_h: int = 24
    label_delay_h: int = 24
    drift: DriftConfig | None = None

    @property
    def start_dt(self) -> dt.datetime:
        return dt.datetime.fromisoformat(self.start).astimezone(dt.UTC)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["generator_version"] = GENERATOR_VERSION
        return d


INGEST_DELAY = dt.timedelta(minutes=5)


class Batch(NamedTuple):
    ingest_at: dt.datetime
    table: pa.Table
    watermark: dt.datetime  # all events with available_at <= watermark are in batches so far


@dataclass
class SyntheticData:
    config: ScenarioConfig
    events: pa.Table  # raw events incl. invalid rows (no ingested_at/content_hash)
    observations: pa.Table
    batches: list[Batch] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)


def customer_entity() -> EntityDef:
    return EntityDef(
        name="customer",
        keys=(KeyField(name="customer_id", dtype="string"),),
        description="Synthetic customer (no real person).",
    )


def source_schema() -> SourceSchema:
    return SourceSchema(
        source_id="customer_events",
        entity=customer_entity(),
        fields=(
            FieldSpec(name="event_type", dtype="string", nullable=False, categories=EVENT_TYPES),
            FieldSpec(name="amount", dtype="float64", min_value=0.0, max_value=1_000_000.0),
            FieldSpec(name="channel", dtype="string", categories=CHANNELS),
        ),
        description="Synthetic customer activity events (view/cart/purchase).",
    )


def _ts_array(us: np.ndarray) -> pa.Array:
    return pa.array(us.astype("int64"), pa.int64()).cast(TS_TYPE)


def generate(cfg: ScenarioConfig) -> SyntheticData:
    rng = np.random.default_rng(cfg.seed)
    n, days = cfg.n_customers, cfg.days
    start_us = int(cfg.start_dt.timestamp()) * US_PER_S
    day_us = 86400 * US_PER_S

    lam = rng.lognormal(mean=0.0, sigma=0.8, size=n)
    lam = lam / lam.mean()
    spend = rng.lognormal(mean=3.4, sigma=0.4, size=n)
    pref = rng.choice(3, size=n, p=[0.5, 0.35, 0.15])
    stationary_active = cfg.p_dormant_to_active / (
        cfg.p_dormant_to_active + cfg.p_active_to_dormant
    )
    active = rng.random(n) < stationary_active
    regime = np.zeros((n, days), dtype=bool)
    for d in range(days):
        regime[:, d] = active
        flip = rng.random(n)
        active = np.where(active, flip >= cfg.p_active_to_dormant, flip < cfg.p_dormant_to_active)
    weekday = np.array([(cfg.start_dt + dt.timedelta(days=d)).weekday() for d in range(days)])
    week_factor = np.where(weekday >= 5, 1.25, 1.0)
    mult = np.where(regime, cfg.active_mult, cfg.dormant_mult)
    rate = cfg.base_view_rate * lam[:, None] * mult * week_factor[None, :]
    views = rng.poisson(rate)
    carts = rng.binomial(views, cfg.cart_prob)
    purchases = rng.binomial(carts, cfg.purchase_prob)

    cust_parts, day_parts, type_parts = [], [], []
    for code, counts in enumerate((views, carts, purchases)):
        flat = counts.ravel()
        idx = np.repeat(np.arange(flat.size), flat)
        cust_parts.append(idx // days)
        day_parts.append(idx % days)
        type_parts.append(np.full(idx.size, code))
    cust = np.concatenate(cust_parts)
    day = np.concatenate(day_parts)
    etype = np.concatenate(type_parts)
    m = cust.size
    hour = rng.choice(24, size=m, p=_HOUR_P)
    sec = rng.integers(0, 3600, size=m)
    event_us = start_us + day * day_us + (hour * 3600 + sec) * US_PER_S

    drift_on = np.zeros(m, dtype=bool)
    if cfg.drift is not None:
        drift_on = day >= cfg.drift.start_day
    # channel: preferred w.p. 0.7 else uniform; drift shifts toward app
    chan = np.where(rng.random(m) < 0.7, pref[cust], rng.integers(0, 3, size=m))
    if cfg.drift is not None:
        to_app = drift_on & (rng.random(m) < cfg.drift.app_share)
        chan = np.where(to_app, 1, chan)
    amount = np.where(etype >= 1, spend[cust] * rng.lognormal(0.0, 0.5, size=m), np.nan)
    if cfg.drift is not None:
        amount = np.where(drift_on, amount * cfg.drift.amount_mult, amount)
    null_amount = (etype == 2) & (rng.random(m) < cfg.null_amount_rate)
    amount = np.where(null_amount, np.nan, np.round(amount, 2))
    chan_null_rate = np.full(m, cfg.null_channel_rate)
    if cfg.drift is not None:
        chan_null_rate = np.where(drift_on, cfg.drift.channel_null_rate, chan_null_rate)
    chan_null = rng.random(m) < chan_null_rate

    # availability
    lag_us = (rng.exponential(90.0, size=m) * US_PER_S).astype(np.int64)
    late = rng.random(m) < cfg.late_fraction
    lag_us = np.where(late, rng.integers(3600, 30 * 3600, size=m) * US_PER_S, lag_us)
    avail_us = event_us + lag_us
    is_store = (chan == 2) & ~chan_null
    nightly = start_us + (day + 1) * day_us + (2 * 3600 + rng.integers(0, 3600, size=m)) * US_PER_S
    avail_us = np.where(is_store, np.maximum(nightly, event_us), avail_us)

    # stable ordering by event time then generate ids
    order = np.lexsort((cust, event_us))
    cust, day, etype, event_us, avail_us = (
        cust[order],
        day[order],
        etype[order],
        event_us[order],
        avail_us[order],
    )
    chan, chan_null, amount = chan[order], chan_null[order], amount[order]
    event_ids = np.array([f"ev{i:08d}" for i in range(m)], dtype=object)
    cust_ids = np.array([f"c{c:05d}" for c in range(n)], dtype=object)[cust]
    chan_str = np.array(CHANNELS, dtype=object)[chan]
    chan_str = chan_str.copy()
    chan_str[chan_null] = None
    type_str = np.array(EVENT_TYPES, dtype=object)[etype]
    revision = np.zeros(m, dtype=np.int64)

    # corrections (revision 1)
    purch_idx = np.flatnonzero(etype == 2)
    corr = purch_idx[rng.random(purch_idx.size) < cfg.correction_rate]
    tcorr = purch_idx[rng.random(purch_idx.size) < cfg.time_correction_rate]
    tcorr = np.setdiff1d(tcorr, corr)
    final_event_us = event_us.copy()
    c_amount = np.round(amount[corr] * rng.uniform(0.4, 0.95, size=corr.size), 2)
    c_avail = avail_us[corr] + rng.integers(6 * 3600, 72 * 3600, size=corr.size) * US_PER_S
    t_shift = rng.integers(3600, 20 * 3600, size=tcorr.size) * US_PER_S
    t_event = event_us[tcorr] - t_shift
    t_avail = avail_us[tcorr] + rng.integers(12 * 3600, 48 * 3600, size=tcorr.size) * US_PER_S
    final_event_us[tcorr] = t_event

    def cols(
        idx: np.ndarray, ev_us: np.ndarray, av_us: np.ndarray, amt: np.ndarray, rev: int
    ) -> dict[str, Any]:
        return {
            "event_id": event_ids[idx],
            "revision": np.full(idx.size, rev, dtype=np.int64),
            "customer_id": cust_ids[idx],
            "event_time": ev_us,
            "available_at": av_us,
            "event_type": type_str[idx],
            "amount": amt,
            "channel": chan_str[idx],
        }

    base = cols(np.arange(m), event_us, avail_us, amount, 0)
    base["revision"] = revision
    parts = [
        base,
        cols(corr, event_us[corr], c_avail, c_amount, 1),
        cols(tcorr, t_event, t_avail, amount[tcorr], 1),
    ]

    # invalid rows (copies of random valid rows with one corruption each)
    n_bad = round(m * cfg.invalid_rate)
    if n_bad:
        bad_src = rng.choice(m, size=n_bad, replace=False)
        kind = rng.integers(0, 3, size=n_bad)
        bad = cols(
            bad_src, event_us[bad_src].copy(), avail_us[bad_src].copy(), amount[bad_src].copy(), 0
        )
        bad["event_id"] = np.array([f"bad{i:06d}" for i in range(n_bad)], dtype=object)
        bad["amount"] = np.where(
            kind == 0, -abs(np.nan_to_num(bad["amount"], nan=5.0)) - 1, bad["amount"]
        )
        bad["event_type"] = np.where(kind == 1, "refund", bad["event_type"])
        bad["available_at"] = np.where(
            kind == 2, bad["event_time"] - 3600 * US_PER_S, bad["available_at"]
        )
        parts.append(bad)

    def to_table(p: dict[str, Any]) -> pa.Table:
        amt = p["amount"].astype(float)
        return pa.table(
            {
                "event_id": pa.array(p["event_id"].tolist(), pa.string()),
                "revision": pa.array(p["revision"], pa.int64()),
                "customer_id": pa.array(p["customer_id"].tolist(), pa.string()),
                "event_time": _ts_array(np.asarray(p["event_time"])),
                "available_at": _ts_array(np.asarray(p["available_at"])),
                "event_type": pa.array(p["event_type"].tolist(), pa.string()),
                "amount": pa.array(amt, pa.float64(), mask=np.isnan(amt)),
                "channel": pa.array(p["channel"].tolist(), pa.string()),
            }
        )

    events = pa.concat_tables([to_table(p) for p in parts])

    # observations + labels from final purchase times
    purchase_final = final_event_us[etype == 2]
    purchase_cust = cust[etype == 2]
    per_cust: list[np.ndarray] = [np.empty(0, dtype=np.int64)] * n
    if purchase_cust.size:
        srt = np.lexsort((purchase_final, purchase_cust))
        pc_sorted, pf_sorted = purchase_cust[srt], purchase_final[srt]
        bounds = np.searchsorted(pc_sorted, np.arange(n + 1))
        per_cust = [pf_sorted[bounds[i] : bounds[i + 1]] for i in range(n)]
    horizon_us = cfg.label_horizon_h * 3600 * US_PER_S
    delay_us = cfg.label_delay_h * 3600 * US_PER_S
    obs_rows: dict[str, list[Any]] = {
        k: []
        for k in ("observation_id", "customer_id", "prediction_time", "label", "label_available_at")
    }
    end_us = start_us + days * day_us
    for d in range(cfg.obs_start_day, days):
        t_us = start_us + d * day_us + cfg.prediction_hour * 3600 * US_PER_S
        if t_us + horizon_us > end_us:
            break
        chosen = np.flatnonzero(rng.random(n) < cfg.obs_fraction)
        for c in chosen:
            p = per_cust[c]
            lo = np.searchsorted(p, t_us, side="right")
            hi = np.searchsorted(p, t_us + horizon_us, side="right")
            obs_rows["observation_id"].append(f"obs_{c:05d}_{d:03d}")
            obs_rows["customer_id"].append(f"c{c:05d}")
            obs_rows["prediction_time"].append(t_us)
            obs_rows["label"].append(int(hi > lo))
            obs_rows["label_available_at"].append(t_us + horizon_us + delay_us)
    observations = pa.table(
        {
            "observation_id": pa.array(obs_rows["observation_id"], pa.string()),
            "customer_id": pa.array(obs_rows["customer_id"], pa.string()),
            "prediction_time": _ts_array(np.array(obs_rows["prediction_time"], dtype=np.int64)),
            "label": pa.array(obs_rows["label"], pa.int64()),
            "label_available_at": _ts_array(
                np.array(obs_rows["label_available_at"], dtype=np.int64)
            ),
        }
    )

    # daily ingestion batches: available_at in (D - 1d, D], ingested at D + 5 min,
    # declared watermark D (ceil keeps an exact midnight in the batch ending there)
    av_end = pc.ceil_temporal(events.column("available_at"), unit="day")
    batches = []
    for d in sorted(set(av_end.to_pylist())):
        part = events.filter(pc.equal(av_end, pa.scalar(d, TS_TYPE)))
        batches.append(Batch(d + INGEST_DELAY, part, d))
    labels = observations.column("label").to_numpy()
    stats = {
        "events_total": events.num_rows,
        "events_valid_rev0": int(m),
        "corrections_amount": int(corr.size),
        "corrections_time": int(tcorr.size),
        "invalid_injected": int(n_bad),
        "late_non_store": int((late & ~is_store).sum()),
        "store_nightly": int(is_store.sum()),
        "observations": observations.num_rows,
        "label_prevalence": float(labels.mean()) if labels.size else 0.0,
        "batches": len(batches),
    }
    return SyntheticData(cfg, events, observations, batches, stats)
