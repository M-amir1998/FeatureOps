"""Monitoring runs: freshness, source health, data quality and drift.

``build_reference`` freezes a profile of a reference window (registry object
``monitor_reference``). ``run_monitor`` evaluates a current window (an online
generation by default) against it and produces a report with one check per
(category, feature, statistic):

* status ``ok`` / ``warn`` / ``alert``, or ``insufficient_data`` when a
  feature's sample is below ``min_sample_size`` (never silently ``ok``); a
  current window with fewer rows than that raises the overall status to at
  least ``warn``;
* the overall status is the most severe of ok/warn/alert.

Reference warm-up guard: if reference rows were observed within the first
``max feature window`` of source history, their windowed features are
truncated (a window cannot look back before the data starts) and would read
as drift against a fully warmed-up serving window. The truncated fraction is
recorded and reported as a reference warning.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any

from featureops.errors import IncompatibleError, InvalidInputError, NotFoundError
from featureops.hashing import content_digest, short_id
from featureops.monitoring.profile import PROFILE_VERSION, build_profile, compare_feature
from featureops.monitoring.windows import Window, dataset_window, generation_window
from featureops.offline.duck import duck
from featureops.timeutil import ensure_utc, iso, parse_duration, parse_utc

if TYPE_CHECKING:
    from featureops.config import MonitoringSettings
    from featureops.ingest.snapshots import Snapshot
    from featureops.platform import Platform

REFERENCE_KIND = "monitor_reference"
REPORT_KIND = "monitor_report"
SEVERITY = {"ok": 0, "insufficient_data": 0, "warn": 1, "alert": 2}


@dataclass
class Check:
    category: str  # freshness | source | quality | drift
    name: str
    status: str
    value: float | int | None
    threshold: str
    feature: str | None = None
    detail: dict[str, Any] = field(default_factory=dict)


def _grade(value: float, warn: float, alert: float) -> str:
    if value >= alert:
        return "alert"
    if value >= warn:
        return "warn"
    return "ok"


# ---------------------------------------------------------------- reference
def build_reference(
    p: Platform,
    dataset_id: str,
    *,
    split: str = "test",
    bins: int = 10,
    max_categories: int = 20,
) -> dict[str, Any]:
    """Freeze a reference profile from a training dataset split (immutable object)."""
    w = dataset_window(p, dataset_id, split)
    reg = p.features.get(w.feature_set)
    if reg.fingerprint != w.fingerprint:
        raise IncompatibleError("dataset was built from a different feature definition")
    feats = [{"name": f.name, "dtype": f.dtype} for f in reg.definition.features]
    identity = {
        "window": {"kind": w.kind, "id": w.id, "split": split},
        "feature_set": w.feature_set,
        "fingerprint": w.fingerprint,
        "bins": bins,
        "max_categories": max_categories,
        "profile_version": PROFILE_VERSION,
    }
    ref_id = short_id("ref", identity)
    existing = p.registry.find_object(REFERENCE_KIND, ref_id)
    if existing is not None:
        return existing.manifest
    if w.table.num_rows == 0:
        raise InvalidInputError(f"dataset split {split} is empty")
    snap = p.snapshots.get_snapshot(str(w.detail["snapshot_id"]))
    max_window = dt.timedelta(seconds=reg.definition.max_window_seconds())
    warm_until = (
        parse_utc(str(snap.manifest["min_event_time"]), field="min_event_time") + max_window
    )
    times = w.table.column("prediction_time").to_pylist()
    truncated = sum(1 for t in times if t < warm_until)
    warnings = []
    if truncated:
        warnings.append(
            f"{truncated / len(times):.0%} of reference rows were observed before "
            f"{iso(warm_until)} (source start + max window "
            f"{reg.definition.max_window_seconds() // 3600}h): "
            "their windowed features are truncated (warm-up) and will read as drift"
        )
    manifest = {
        "reference_id": ref_id,
        **identity,
        "window_detail": w.detail,
        "rows": w.table.num_rows,
        "warmup": {
            "warm_until": iso(warm_until),
            "truncated_rows": truncated,
            "truncated_fraction": truncated / len(times),
        },
        "warnings": warnings,
        "profile": build_profile(w.table, feats, bins=bins, max_categories=max_categories),
        "created_at": iso(p.clock.now()),
    }
    with p.registry.tx() as tx:
        tx.put_object(REFERENCE_KIND, ref_id, manifest, name=w.feature_set, identity=identity)
        tx.audit("monitor.reference", ref_id, {"dataset_id": dataset_id, "split": split})
    return manifest


# ---------------------------------------------------------------- checks
def freshness_checks(
    p: Platform, w: Window, now: dt.datetime, s: MonitoringSettings
) -> list[Check]:
    if w.kind != "generation":
        return []
    out = []
    age = (now - parse_utc(str(w.detail["as_of"]), field="as_of")).total_seconds()
    limit = parse_duration(s.max_generation_age).total_seconds()
    out.append(
        Check(
            "freshness",
            "generation_age_hours",
            _grade(age, 0.75 * limit, limit),
            round(age / 3600, 3),
            f"warn>={0.75 * limit / 3600:g}h alert>={limit / 3600:g}h",
            detail={"as_of": w.detail["as_of"], "now": iso(now)},
        )
    )
    reg = p.features.get(w.feature_set)
    head = snapshot_as_of(p, reg.definition.source, now)
    if head is None:
        return out
    head_id = head.snapshot_id
    lag = (now - head.watermark).total_seconds()
    lag_limit = parse_duration(s.max_source_lag).total_seconds()
    out.append(
        Check(
            "freshness",
            "source_watermark_lag_hours",
            "alert" if lag > lag_limit else "ok",
            round(lag / 3600, 3),
            f"alert>{lag_limit / 3600:g}h",
            detail={"snapshot_id": head_id, "availability_watermark": iso(head.watermark)},
        )
    )
    late_rows, chain = 0, 0
    cur: Snapshot | None = head
    while cur is not None and chain < 7:  # last 7 ingested snapshots
        late_rows += int(cur.manifest.get("late_rows", 0))
        parent = cur.manifest.get("parent_snapshot_id")
        cur = p.snapshots.get_snapshot(str(parent)) if parent else None
        chain += 1
    out.append(
        Check(
            "freshness",
            "watermark_violations",
            "warn" if late_rows else "ok",
            late_rows,
            "warn>0 (rows arriving at or before the previous watermark)",
            detail={"snapshots_checked": chain},
        )
    )
    return out


def snapshot_as_of(p: Platform, source: str, now: dt.datetime) -> Snapshot | None:
    """Latest snapshot of ``source`` ingested at or before ``now`` (walks the head chain)."""
    head_id = p.snapshots.head(source)
    cur = p.snapshots.get_snapshot(head_id) if head_id else None
    limit = iso(now)
    while cur is not None:
        created = str((cur.manifest.get("run") or {}).get("created_at") or "")
        if created and created <= limit:
            return cur
        parent = cur.manifest.get("parent_snapshot_id")
        cur = p.snapshots.get_snapshot(str(parent)) if parent else None
    return None


def source_checks(p: Platform, w: Window, s: MonitoringSettings) -> list[Check]:
    """Health of the source data the window was computed from (its last 7 days)."""
    snap_id = w.detail.get("snapshot_id")
    if not snap_id:
        return []
    snap = p.snapshots.get_snapshot(str(snap_id))
    hi = snap.watermark
    lo = hi - dt.timedelta(days=7)
    files = [str(f) for f in p.snapshots.file_paths(snap)]
    late_s = int(parse_duration(s.late_arrival_threshold).total_seconds())
    with duck(p.cfg.duckdb, p.ws.tmp_dir) as con:
        row = con.execute(
            "SELECT count(*), "
            f"count(*) FILTER (WHERE available_at - event_time > INTERVAL ({late_s}) SECOND), "
            "count(*) FILTER (WHERE revision > 0) "
            "FROM read_parquet($files) WHERE available_at > $lo AND available_at <= $hi",
            {"files": files, "lo": lo, "hi": hi},
        ).fetchone()
    assert row is not None
    n, late, corrections = int(row[0]), int(row[1]), int(row[2])
    out = []
    if n < s.min_sample_size:
        status, ratio = "insufficient_data", None
    else:
        ratio = late / n
        status = "alert" if ratio > s.max_late_ratio else "ok"
    window = {"from": iso(lo), "to": iso(hi), "event_revisions": n}
    out.append(
        Check(
            "source",
            "late_arrival_ratio",
            status,
            None if ratio is None else round(ratio, 4),
            f"alert>{s.max_late_ratio:g} (available_at - event_time > {s.late_arrival_threshold})",
            detail=window,
        )
    )
    out.append(
        Check(
            "source",
            "correction_ratio",
            "ok",
            round(corrections / n, 4) if n else None,
            "informational",
            detail=window,
        )
    )
    since = iso(hi - dt.timedelta(days=7))
    received = rejected = 0
    for ev in p.registry.audit_log(limit=500, kind="ingest"):
        if ev["created_at"] > since:
            d = ev["detail"]
            received += int(d.get("new_rows", 0)) + int(d.get("rejected", 0))
            rejected += int(d.get("rejected", 0))
    q_ratio = rejected / received if received else 0.0
    out.append(
        Check(
            "source",
            "quarantine_ratio",
            "alert" if q_ratio > s.max_quarantine_ratio else "ok",
            round(q_ratio, 5),
            f"alert>{s.max_quarantine_ratio:g}",
            detail={"received": received, "rejected": rejected, "since": since},
        )
    )
    return out


def drift_and_quality_checks(ref: dict[str, Any], w: Window, s: MonitoringSettings) -> list[Check]:
    out: list[Check] = []
    n = w.table.num_rows
    out.append(
        Check(
            "quality",
            "row_count",
            # a window too small to judge must not let the overall status read "ok"
            "ok" if n >= s.min_sample_size else "warn",
            n,
            f"warn<{s.min_sample_size} (min_sample_size)",
        )
    )
    tvd_warn = s.categorical_tvd_alert / 2
    for name, rp in ref["profile"].items():
        st = compare_feature(rp, w.table.column(name))
        small = st["n_non_null"] < s.min_sample_size
        if st["kind"] == "numeric":
            if st["non_finite"]:
                out.append(Check("quality", "non_finite", "alert", st["non_finite"], ">0", name))
            if st["n_non_null"] == 0 and n:
                out.append(Check("quality", "all_null", "alert", 1.0, "null_rate=1", name))
            elif st["std"] == 0 and (rp.get("std") or 0) > 0:
                out.append(
                    Check("quality", "constant", "warn", st["min"], "reference not constant", name)
                )
            out.append(
                Check(
                    "drift",
                    "psi",
                    "insufficient_data" if small else _grade(st["psi"], s.psi_warn, s.psi_alert),
                    round(st["psi"], 4),
                    f"warn>={s.psi_warn:g} alert>={s.psi_alert:g}",
                    name,
                    {
                        "edges": rp["edges"],
                        "reference": rp["proportions"],
                        "current": st["proportions"],
                        "reference_mean": rp["mean"],
                        "current_mean": st["mean"],
                    },
                )
            )
        else:
            out.append(
                Check(
                    "drift",
                    "tvd",
                    "insufficient_data"
                    if small
                    else _grade(st["tvd"], tvd_warn, s.categorical_tvd_alert),
                    round(st["tvd"], 4),
                    f"warn>={tvd_warn:g} alert>={s.categorical_tvd_alert:g}",
                    name,
                    {
                        "js_divergence": round(st["js"], 4),
                        "reference": rp["proportions"],
                        "current": st["proportions"],
                    },
                )
            )
        delta = abs(st["null_rate"] - rp["null_rate"])
        out.append(
            Check(
                "drift",
                "null_rate_delta",
                "insufficient_data"
                if n < s.min_sample_size
                else _grade(delta, s.null_rate_delta_alert / 2, s.null_rate_delta_alert),
                round(delta, 4),
                f"warn>={s.null_rate_delta_alert / 2:g} alert>={s.null_rate_delta_alert:g}",
                name,
                {"reference": rp["null_rate"], "current": st["null_rate"]},
            )
        )
    return out


# ---------------------------------------------------------------- run
@dataclass
class MonitorReport:
    report_id: str
    created_at: str
    now: str
    feature_set: str
    reference: dict[str, Any]
    current: dict[str, Any]
    status: str
    counts: dict[str, int]
    checks: list[Check]
    synthetic_data: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def alerts(self) -> list[Check]:
        return [c for c in self.checks if c.status == "alert"]


def run_monitor(
    p: Platform,
    reference_id: str,
    *,
    generation_id: str | None = None,
    window: Window | None = None,
    now: dt.datetime | None = None,
    persist: bool = True,
) -> MonitorReport:
    from featureops.monitoring.report import write_report

    ref_obj = p.registry.find_object(REFERENCE_KIND, reference_id)
    if ref_obj is None:
        raise NotFoundError(f"monitor reference {reference_id} not found")
    ref = ref_obj.manifest
    if window is None:
        if generation_id is None:
            cur = p.online.current(ref["feature_set"])
            if cur is None:
                raise NotFoundError(f"no current generation for {ref['feature_set']}")
            generation_id = cur.generation_id
        window = generation_window(p, generation_id)
    if window.fingerprint != ref["fingerprint"]:
        raise IncompatibleError(
            "current window and reference use different feature definitions",
            details={"reference": ref["fingerprint"][:16], "current": window.fingerprint[:16]},
        )
    s = p.cfg.monitoring
    at = ensure_utc(now) if now is not None else p.clock.now()
    checks = [
        *freshness_checks(p, window, at, s),
        *source_checks(p, window, s),
        *drift_and_quality_checks(ref, window, s),
    ]
    counts = {k: sum(1 for c in checks if c.status == k) for k in SEVERITY}
    worst = max((SEVERITY[c.status] for c in checks), default=0)
    status = {0: "ok", 1: "warn", 2: "alert"}[worst]
    current = {"kind": window.kind, "id": window.id, **window.detail}
    report_id = short_id(
        "mon",
        {
            "reference": reference_id,
            "current": [window.kind, window.id],
            "now": iso(at),
            "settings": content_digest(s.model_dump(mode="json")),
        },
    )
    report = MonitorReport(
        report_id,
        iso(p.clock.now()),
        iso(at),
        ref["feature_set"],
        {
            "reference_id": reference_id,
            "window": ref["window"],
            "rows": ref["rows"],
            "warnings": ref["warnings"],
        },
        current,
        status,
        counts,
        checks,
    )
    if persist:
        write_report(p, report)
    return report
