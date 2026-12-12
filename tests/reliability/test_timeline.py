"""Incident timeline from recorded events, on a crash-and-recover workspace."""

from __future__ import annotations

import json
import shutil
from collections.abc import Iterator
from pathlib import Path

import pytest
from typer.testing import CliRunner

from featureops.cli.main import _register_subcommands, app
from featureops.failpoints import SimulatedCrash
from featureops.timeline import build_timeline, render_markdown
from featureops.timeutil import parse_utc
from tests.reliability import scenario as sc

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def incident(tmp_path_factory: pytest.TempPathFactory) -> Iterator[dict[str, object]]:
    with pytest.MonkeyPatch.context() as monkeypatch:
        yield _incident(tmp_path_factory.mktemp("timeline"), monkeypatch)


def _incident(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    """Crash after publish, crash before parity, then recover and roll back."""
    base = tmp_path / "base"
    sc.prepare_base(base)
    root = tmp_path / "ws"
    shutil.copytree(base, root)
    p = sc.open_platform(root)
    g0 = p.online.current(sc.FSV)
    assert g0 is not None
    sc.run_step(p, "ingest")
    monkeypatch.setenv("FEATUREOPS_FAILPOINTS", "materialize.after_publish:raise")
    with pytest.raises(SimulatedCrash):
        sc.run_step(p, "materialize")
    monkeypatch.delenv("FEATUREOPS_FAILPOINTS")
    g1 = p.online.current(sc.FSV)
    assert g1 is not None
    during_publish_gap = build_timeline(p)
    sc.run_step(p, "materialize", retry=True)
    monkeypatch.setenv("FEATUREOPS_FAILPOINTS", "pipeline.before.parity:raise")
    with pytest.raises(SimulatedCrash):
        sc.run_step(p, "refresh")
    monkeypatch.delenv("FEATUREOPS_FAILPOINTS")
    during_dead_task = build_timeline(p)
    sc.run_step(p, "refresh", retry=True)
    g2 = p.online.current(sc.FSV)
    assert g2 is not None
    p.materializer.rollback(sc.FSV, g1.generation_id, reason="bad | data\nsecond line")
    return {
        "p": p,
        "root": root,
        "g1": g1.generation_id,
        "g2": g2.generation_id,
        "gap": during_publish_gap,
        "dead": during_dead_task,
    }


def test_timeline_orders_recorded_events_and_labels_inferences(
    incident: dict[str, object],
) -> None:
    p = incident["p"]
    tl = build_timeline(p)  # type: ignore[arg-type]
    keys = [(e.at, e.source, e.seq) for e in tl.events]
    rank = {"registry": 0, "online": 1, "pipeline": 2}
    assert keys == sorted(keys, key=lambda k: (k[0], rank[k[1]], k[2]))
    kinds = [e.kind for e in tl.events]
    for k in (
        "ingest",
        "materialize.publish",
        "materialize.publish_recovered",
        "online.publish",
        "pipeline.start",
        "pipeline.finish",
        "task.succeeded",
        "online.rollback",
        "materialize.rollback",
    ):
        assert k in kinds, k
    recovered = next(e for e in tl.events if e.kind == "materialize.publish_recovered")
    assert recovered.subject == incident["g1"] and "repaired via retry" in str(recovered.inferred)
    parity = next(e for e in tl.events if e.subject and e.subject.endswith("/parity"))
    assert parity.kind == "task.succeeded" and "attempts=2" in str(parity.inferred)
    # once repaired, the publish switch is matched by a registry event
    pub = next(e for e in tl.events if e.kind == "online.publish" and e.subject == incident["g1"])
    assert pub.inferred is None
    assert not tl.truncated


def test_timeline_shows_gaps_while_the_incident_is_open(incident: dict[str, object]) -> None:
    gap = incident["gap"]
    pub = next(
        e
        for e in gap.events  # type: ignore[attr-defined]
        if e.kind == "online.publish" and e.subject == incident["g1"]
    )
    assert "no registry publish event" in str(pub.inferred)
    dead = incident["dead"]
    parity = next(
        e
        for e in dead.events  # type: ignore[attr-defined]
        if e.subject and e.subject.endswith("/parity")
    )
    assert parity.kind == "task.running" and "process likely died" in str(parity.inferred)


def test_timeline_filters_markdown_escaping_and_privacy(incident: dict[str, object]) -> None:
    p = incident["p"]
    root = incident["root"]
    md = render_markdown(build_timeline(p))  # type: ignore[arg-type]
    assert "bad \\| data second line" in md
    assert str(root) not in md and Path(str(root)).as_posix() not in md
    for line in md.splitlines():
        if line.startswith("| 20"):
            assert line.count(" | ") == 5, line  # 6 cells, no broken rows
    only = build_timeline(p, subject=str(incident["g2"]))  # type: ignore[arg-type]
    assert only.events and all(
        str(incident["g2"]) in (e.subject or "") or str(incident["g2"]) in str(e.detail)
        for e in only.events
    )
    full = build_timeline(p)  # type: ignore[arg-type]
    capped = build_timeline(p, limit=3)  # type: ignore[arg-type]
    assert capped.truncated and capped.events == full.events[-3:]  # newest kept
    last = build_timeline(p).events[-1]  # type: ignore[arg-type]
    late = build_timeline(p, since=parse_utc(last.at))  # type: ignore[arg-type]
    assert late.events and all(e.at >= last.at for e in late.events)


def test_timeline_cli_json(incident: dict[str, object], tmp_path: Path) -> None:
    root = incident["root"]
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        f"root: {Path(str(root)).as_posix()}\nfeature_repo: {(REPO / 'feature_repo').as_posix()}\n",
        encoding="utf-8",
    )
    _register_subcommands()
    out = tmp_path / "timeline.md"
    res = CliRunner().invoke(
        app, ["timeline", "--config", str(cfg), "--json", "--output", str(out)]
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.output)
    assert data["count"] == len(data["events"]) > 0 and not data["truncated"]
    assert out.read_text(encoding="utf-8").startswith("# FeatureOps timeline")
