"""Incident timeline reconstructed from what the platform recorded.

Sources, merged and sorted by ``(timestamp, source, seq)``:

* ``registry``: the append-only audit log (ingest, materialize, pipeline,
  release, monitoring events);
* ``online``: the online store's pointer switch log (publish / rollback);
* ``pipeline``: the last recorded state of every pipeline task.

The timeline only shows recorded facts. A killed process records nothing at
the moment it dies, so crashes are *inferred* from their traces and labelled
as such (``inferred`` in the event): a task with more than one attempt, a
task left ``running`` while no process holds the writer lock, or an online
switch with no matching registry audit event. ``task_runs`` keeps only the
last start/finish time and an attempt count per task, so individual attempts
are not reconstructed.

If more events match than ``limit``, the newest are kept and the result is
marked truncated; narrow the range with ``since``/``until`` to see older
ones. Absolute workspace paths are redacted from details.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any

from featureops.locking import writer_lock_is_free
from featureops.timeutil import iso

if TYPE_CHECKING:
    from featureops.platform import Platform

MAX_EVENTS = 10_000
_SOURCE_RANK = {"registry": 0, "online": 1, "pipeline": 2}
_PUBLISH_AUDITS = ("materialize.publish", "materialize.publish_recovered")


@dataclass(frozen=True)
class TimelineEvent:
    at: str
    source: str
    kind: str
    subject: str | None
    detail: dict[str, Any] = field(default_factory=dict)
    inferred: str | None = None
    seq: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Timeline:
    events: list[TimelineEvent]
    truncated: bool
    since: str | None
    until: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "since": self.since,
            "until": self.until,
            "count": len(self.events),
            "truncated": self.truncated,
            "events": [e.to_dict() for e in self.events],
        }


def _in_range(at: str | None, since: str | None, until: str | None) -> bool:
    if at is None:
        return False
    return (since is None or at >= since) and (until is None or at <= until)


def _redact(value: Any, roots: tuple[str, ...]) -> Any:
    if isinstance(value, str):
        for r in roots:
            value = value.replace(r, "<workspace>")
        return value
    if isinstance(value, dict):
        return {k: _redact(v, roots) for k, v in value.items()}
    if isinstance(value, list):
        return [_redact(v, roots) for v in value]
    return value


def build_timeline(
    p: Platform,
    *,
    since: dt.datetime | None = None,
    until: dt.datetime | None = None,
    subject: str | None = None,
    limit: int = 500,
) -> Timeline:
    """Merge recorded events into one ordered timeline (read-only)."""
    limit = max(1, min(int(limit), MAX_EVENTS))
    lo = iso(since) if since else None
    hi = iso(until) if until else None
    root = p.ws.root.resolve()
    roots = tuple(sorted({str(root), root.as_posix()}, key=len, reverse=True))
    events: list[TimelineEvent] = []

    audits, truncated = p.registry.audit_events(since=lo, until=hi, limit=MAX_EVENTS)
    audited_generations = {
        str(a["object_id"]) for a in audits if a["kind"] in _PUBLISH_AUDITS and a["object_id"]
    }
    rollback_audited = {str(a["object_id"]) for a in audits if a["kind"] == "materialize.rollback"}
    for a in audits:
        note = None
        if a["kind"] == "materialize.publish_recovered":
            via = a["detail"].get("via", "?")
            note = f"publish completed before an interruption; registry repaired via {via}"
        events.append(
            TimelineEvent(
                a["created_at"], "registry", a["kind"], a["object_id"], a["detail"], note, a["seq"]
            )
        )

    if p.ws.online_path.exists():  # never create a store just to read it
        for s in p.online.switch_events():
            if not _in_range(s["at"], lo, hi):
                continue
            note = None
            target = str(s["to"])
            # stored action: the publish reason (e.g. "materialize") or "rollback[:reason]"
            raw = str(s["action"])
            is_rollback = raw == "rollback" or raw.startswith("rollback:")
            detail: dict[str, Any] = {
                "feature_set_version": s["feature_set_version"],
                "from": s["from"],
            }
            if is_rollback:
                detail["reason"] = raw.partition(":")[2]
                if target not in rollback_audited:
                    note = "no registry rollback event recorded"
            else:
                detail["via"] = raw
                if target not in audited_generations:
                    note = "no registry publish event: interrupted before the registry update"
            events.append(
                TimelineEvent(
                    s["at"],
                    "online",
                    "online.rollback" if is_rollback else "online.publish",
                    target,
                    detail,
                    note,
                    s["seq"],
                )
            )

    lock_free = writer_lock_is_free(p.ws.lock_path)
    for i, t in enumerate(p.registry.task_runs()):
        at = t["finished_at"] or t["started_at"]
        if not _in_range(at, lo, hi):
            continue
        note = None
        if t["status"] == "running" and lock_free:
            note = "left running with no writer holding the lock: the process likely died"
        elif int(t["attempts"]) > 1:
            note = f"attempts={t['attempts']}: retried or resumed after a failure or interruption"
        tdetail: dict[str, Any] = {"attempts": t["attempts"]}
        if t["error"]:
            tdetail["error"] = t["error"]
        events.append(
            TimelineEvent(
                str(at),
                "pipeline",
                f"task.{t['status']}",
                f"{t['run_id']}/{t['task']}",
                tdetail,
                note,
                i,
            )
        )

    if subject:
        events = [
            e
            for e in events
            if (e.subject and subject in e.subject) or subject in str(e.detail.values())
        ]
    events.sort(key=lambda e: (e.at, _SOURCE_RANK[e.source], e.seq))
    if len(events) > limit:  # an incident view needs the latest events
        events, truncated = events[-limit:], True
    events = [
        TimelineEvent(
            e.at, e.source, e.kind, e.subject, _redact(e.detail, roots), e.inferred, e.seq
        )
        for e in events
    ]
    return Timeline(events, truncated, lo, hi)


def _cell(value: Any, width: int = 120) -> str:
    text = str(value) if value is not None else ""
    text = text.replace("\\", "\\\\").replace("|", "\\|").replace("\r", " ").replace("\n", " ")
    return text if len(text) <= width else text[: width - 3] + "..."


def _summary(detail: dict[str, Any]) -> str:
    parts = []
    for k, v in detail.items():
        if isinstance(v, dict | list):
            v = f"<{type(v).__name__} of {len(v)}>"
        parts.append(f"{k}={v}")
    return ", ".join(parts)


def render_markdown(tl: Timeline) -> str:
    lines = [
        "# FeatureOps timeline",
        "",
        f"Range: {tl.since or 'start'} .. {tl.until or 'now'} | events: {len(tl.events)}"
        + (" | **truncated: older events omitted**" if tl.truncated else ""),
        "",
        "Rows marked *inferred* are deductions from recorded traces, not recorded events.",
        "",
        "| time (UTC) | source | event | subject | detail | inferred |",
        "|---|---|---|---|---|---|",
    ]
    for e in tl.events:
        lines.append(
            "| "
            + " | ".join(
                _cell(x)
                for x in (e.at, e.source, e.kind, e.subject, _summary(e.detail), e.inferred)
            )
            + " |"
        )
    return "\n".join(lines) + "\n"
