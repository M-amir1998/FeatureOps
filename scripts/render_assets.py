"""Regenerate the README/docs figures and docs/assets/manifest.json.

    uv run python scripts/render_assets.py

Measured figures come from a fresh, deterministic ``featureops demo run`` in a
throwaway workspace (``.featureops/assets-demo``, settings and seed from
``configs/demo.yaml``):

* ``lineage.svg``  - the lineage graph of the deployed bundle, as stored in
  the registry manifests;
* ``drift.svg``    - per-feature drift scores of the no-shift control and of
  the window after the injected drift, from the two monitor reports.

The benchmark charts are the committed ``results/bench/<run_id>/*.svg`` files
and are referenced, not copied. Conceptual figures are drawn from fixed
geometry and say so in their title: ``architecture.svg`` (components and data
flow) and ``point_in_time.svg``, which draws the hand-written fixture that
``tests/oracle/test_point_in_time.py::test_hand_written_temporal_semantics``
asserts (event times, availability times and expected values are the
fixture's). The manifest records, for every figure, its kind and its inputs.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from html import escape
from pathlib import Path
from typing import Any

from featureops.bench.report import DARK, FONT, LIGHT, nice_ticks

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "docs" / "assets"
BENCH_RUN = "bench_20261212T151232Z"
WORKSPACE = ROOT / ".featureops" / "assets-demo"


# --------------------------------------------------------------- style
def style() -> str:
    def block(c: dict[str, str]) -> str:
        return (
            f".bg{{fill:{c['bg']}}} .ink{{fill:{c['ink']}}} .ink2{{fill:{c['ink2']}}} "
            f".s1{{fill:{c['s1']}}} .s2{{fill:{c['s2']}}} "
            f".st1{{stroke:{c['s1']};fill:none}} .st2{{stroke:{c['s2']};fill:none}} "
            f".stn{{stroke:{c['axis']};fill:none}} .box{{fill:{c['bg']};stroke:{c['axis']}}} "
            f".box1{{fill:{c['bg']};stroke:{c['s1']}}} .box2{{fill:{c['bg']};stroke:{c['s2']}}} "
            f".hollow2{{fill:{c['bg']};stroke:{c['s2']}}} .band{{fill:{c['grid']}}} "
            f".grid{{stroke:{c['grid']}}} .axis{{stroke:{c['axis']}}} "
            f".arrow{{fill:{c['ink2']}}} .edge{{stroke:{c['ink2']};fill:none}}"
        )

    return (
        f"<style>text{{font-family:{FONT}}} {block(LIGHT)} "
        f"@media (prefers-color-scheme: dark){{{block(DARK)}}}</style>"
    )


def svg_open(w: int, h: int, title: str, desc: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" '
        f'height="{h}" role="img" aria-labelledby="t d">',
        style(),
        f'<title id="t">{escape(title)}</title>',
        f'<desc id="d">{escape(desc)}</desc>',
        '<defs><marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
        'markerHeight="7" orient="auto-start-reverse"><path class="arrow" '
        'd="M0,0 L10,5 L0,10 z"/></marker></defs>',
        f'<rect class="bg" width="{w}" height="{h}"/>',
    ]


def text(x: float, y: float, s: str, cls: str = "ink", size: int = 12, **attrs: str) -> str:
    extra = "".join(f' {k.replace("_", "-")}="{v}"' for k, v in attrs.items())
    return (
        f'<text class="{cls}" x="{x:.1f}" y="{y:.1f}" font-size="{size}"{extra}>{escape(s)}</text>'
    )


# --------------------------------------------------------------- conceptual
def architecture_svg() -> str:
    w, h = 960, 330
    bw, bh = 140, 62
    parts = svg_open(
        w,
        h,
        "FeatureOps architecture (conceptual)",
        "Immutable event snapshots and one versioned feature definition feed two paths: "
        "an offline point-in-time join that builds training datasets for CPU models, and "
        "materialization of online generations. The serving API combines the active model "
        "bundle with the current generation; monitoring checks the served generations.",
    )
    parts.append(text(16, 24, "Architecture (conceptual, not a measured run)", size=14,
                      font_weight="600"))  # fmt: skip
    boxes = {
        "events": (16, 134, "box", "Event history", ["immutable Parquet", "snapshots"]),
        "defs": (182, 134, "box", "Feature definition", ["one versioned spec", "in the registry"]),
        "pit": (364, 64, "box1", "Point-in-time join", ["DuckDB SQL, checked", "by an oracle"]),
        "dataset": (530, 64, "box1", "Training dataset", ["leakage audit,", "temporal splits"]),
        "model": (696, 64, "box1", "CPU model bundle", ["release gates,", "checksums"]),
        "mat": (364, 204, "box2", "Materialization", ["same SQL at as_of,", "atomic publish"]),
        "online": (530, 204, "box2", "Online store", ["SQLite generations,", "parity, TTL"]),
        "serve": (696, 204, "box", "Serving API", ["model + features,", "pinned versions"]),
        "monitor": (812, 134, "box", "Monitoring", ["quality, freshness,", "drift"]),
    }
    for x, y, cls, title, lines in boxes.values():
        parts.append(
            f'<rect class="{cls}" x="{x}" y="{y}" width="{bw}" height="{bh}" rx="8" '
            'stroke-width="1.5"/>'
        )
        parts.append(text(x + 12, y + 22, title, size=13, font_weight="600"))
        for i, line in enumerate(lines):
            parts.append(text(x + 12, y + 40 + 14 * i, line, "ink2", 11))

    def mid(name: str, side: str) -> tuple[float, float]:
        x, y, *_ = boxes[name]
        return {
            "l": (x, y + bh / 2),
            "r": (x + bw, y + bh / 2),
            "t": (x + bw / 2, y),
            "b": (x + bw / 2, y + bh),
        }[side]

    def arrow(a: tuple[float, float], b: tuple[float, float], elbow: bool = False) -> None:
        if elbow:
            mx = (a[0] + b[0]) / 2
            d = (
                f"M{a[0]:.1f},{a[1]:.1f} C{mx:.1f},{a[1]:.1f} "
                f"{mx:.1f},{b[1]:.1f} {b[0]:.1f},{b[1]:.1f}"
            )
        else:
            d = f"M{a[0]:.1f},{a[1]:.1f} L{b[0]:.1f},{b[1]:.1f}"
        parts.append(f'<path class="edge" d="{d}" stroke-width="1.5" marker-end="url(#arr)"/>')

    arrow(mid("events", "r"), mid("defs", "l"))
    arrow(mid("defs", "r"), mid("pit", "l"), elbow=True)
    arrow(mid("defs", "r"), mid("mat", "l"), elbow=True)
    arrow(mid("pit", "r"), mid("dataset", "l"))
    arrow(mid("dataset", "r"), mid("model", "l"))
    arrow(mid("mat", "r"), mid("online", "l"))
    arrow(mid("online", "r"), mid("serve", "l"))
    arrow(mid("model", "b"), mid("serve", "t"))
    arrow(mid("serve", "r"), mid("monitor", "b"), elbow=True)
    parts.append(text(364, 54, "offline: training", "ink2", 11))
    parts.append(text(364, 286, "online: serving", "ink2", 11))
    parts.append(
        text(
            16,
            316,
            "The offline and online paths compile the same definition, so a value served at "
            "time t equals the value the training join computes for t.",
            "ink2",
            11,
        )
    )
    parts.append("</svg>")
    return "\n".join(parts)


# Fixture from tests/oracle/test_point_in_time.py (HAND_EVENTS, observation o1).
PIT_EVENTS = [
    # label, event_time h, available_at h, status, note
    ("e1  amount 10", 10, 10, "in", "counted"),
    ("e2  amount 20", 20, 20, "in", "counted, latest value"),
    ("e3  amount 30", 30, 31, "late", "excluded: available only at 31h"),
    ("e4  amount 40", 40, 40, "future", "excluded: after t"),
    ("e1 corrected to 15", 10, 33, "late", "excluded: correction known at 33h"),
]


def point_in_time_svg() -> str:
    w, h = 960, 360
    left, right, top = 200, 250, 92
    plot_w = w - left - right
    row_h = 34

    def xh(hour: float) -> float:
        return left + plot_w * hour / 44

    parts = svg_open(
        w,
        h,
        "Point-in-time join for one observation (conceptual, from a tested fixture)",
        "Observation at t = 30 hours with cutoff 30 hours. e1 and e2 are counted. e3 happened "
        "at 30 hours but became available at 31 hours, so it is excluded. e4 happened at 40 "
        "hours, after t. The correction of e1 to 15 became known at 33 hours, so the original "
        "value 10 is used. Result: cnt_24h = 2, latest_amount = 20.0, sum_48h = 30.0.",
    )
    parts.append(text(16, 24, "Point-in-time join for one observation", size=14,
                      font_weight="600"))  # fmt: skip
    parts.append(
        text(16, 44, "Conceptual drawing of the fixture asserted in "
             "tests/oracle/test_point_in_time.py (hours since an arbitrary origin)", "ink2", 11)
    )  # fmt: skip
    bottom = top + row_h * len(PIT_EVENTS)
    band_x0, band_x1 = xh(6), xh(30)
    parts.append(
        f'<rect class="band" x="{band_x0:.1f}" y="{top - 18}" width="{band_x1 - band_x0:.1f}" '
        f'height="{bottom - top + 18}" rx="3"/>'
    )
    parts.append(text(band_x0 + 6, top - 6, "cnt_24h window (6h, 30h]", "ink2", 11))
    for hour in range(0, 45, 5):
        x = xh(hour)
        parts.append(
            f'<line class="axis" x1="{x:.1f}" x2="{x:.1f}" y1="{bottom}" y2="{bottom + 5}"/>'
        )
        parts.append(text(x, bottom + 18, f"{hour}h", "ink2", 11, text_anchor="middle"))
    parts.append(f'<line class="axis" x1="{left}" x2="{xh(44):.1f}" y1="{bottom}" y2="{bottom}"/>')
    tx = xh(30)
    parts.append(
        f'<line class="st1" x1="{tx:.1f}" x2="{tx:.1f}" y1="{top - 30}" y2="{bottom}" '
        'stroke-width="2"/>'
    )
    parts.append(text(tx + 6, top - 22, "t = cutoff = 30h", "ink", 11, font_weight="600"))
    for i, (label, et, av, status, note) in enumerate(PIT_EVENTS):
        y = top + row_h * i + row_h / 2
        parts.append(text(left - 14, y + 4, label, "ink", 12, text_anchor="end"))
        if av > et:
            parts.append(
                f'<line class="st2" x1="{xh(et):.1f}" x2="{xh(av):.1f}" y1="{y:.1f}" '
                f'y2="{y:.1f}" stroke-width="2" stroke-dasharray="4 3"/>'
            )
            parts.append(
                f'<line class="st2" x1="{xh(av):.1f}" x2="{xh(av):.1f}" y1="{y - 7:.1f}" '
                f'y2="{y + 7:.1f}" stroke-width="2"/>'
            )
        if status == "in":
            parts.append(f'<circle class="s1" cx="{xh(et):.1f}" cy="{y:.1f}" r="6"/>')
        else:
            parts.append(
                f'<circle class="hollow2" cx="{xh(et):.1f}" cy="{y:.1f}" r="6" stroke-width="2"/>'
            )
        parts.append(text(xh(44) + 16, y + 4, note, "ink" if status == "in" else "ink2", 12))
    ly = bottom + 44
    parts.append(f'<circle class="s1" cx="{left + 6}" cy="{ly - 4}" r="6"/>')
    parts.append(text(left + 18, ly, "visible at the cutoff", "ink2", 11))
    parts.append(
        f'<circle class="hollow2" cx="{left + 176}" cy="{ly - 4}" r="6" stroke-width="2"/>'
    )
    parts.append(text(left + 188, ly, "not visible (future, or not yet available)", "ink2", 11))
    parts.append(
        f'<line class="st2" x1="{left + 452}" x2="{left + 482}" y1="{ly - 4}" y2="{ly - 4}" '
        'stroke-width="2" stroke-dasharray="4 3"/>'
    )
    parts.append(text(left + 490, ly, "event time to availability time", "ink2", 11))
    parts.append(
        text(16, h - 16, "Result at t = 30h:  cnt_24h = 2  ·  latest_amount = 20.0  ·  "
             "sum_48h = 30.0.  A latest-values join without the cutoff would use e4 and the "
             "correction.", "ink", 12, font_weight="600")
    )  # fmt: skip
    parts.append("</svg>")
    return "\n".join(parts)


# --------------------------------------------------------------- measured
KIND_LABEL = {
    "snapshot": "snapshot",
    "feature_set": "feature set",
    "dataset": "dataset",
    "generation": "online generation",
    "training_run": "training run",
    "bundle": "model bundle",
    "deployment": "deployment",
}


def _node_detail(n: dict[str, Any]) -> str:
    kind = n["kind"]
    if kind == "snapshot":
        return f"{n['rows']:,} rows" if "rows" in n else "earlier snapshot"
    if kind == "feature_set":
        return f"fingerprint {n['fingerprint'][:8]}"
    if kind == "dataset":
        return f"{n['rows']:,} rows, audit {'passed' if n['audit_passed'] else 'FAILED'}"
    if kind == "generation":
        return f"as of {n['as_of'][:10]}, {n['rows']:,} rows"
    if kind == "training_run":
        return f"{n['model']}, test PR-AUC {n['test_pr_auc']:.3f}"
    if kind == "bundle":
        return f"{n['model']}, {n['status']}"
    if kind == "deployment":
        return f"pointer seq {n['seq']}"
    return ""


def lineage_svg(graph: dict[str, Any]) -> str:
    # Earlier snapshots in a parent chain carry no attributes; leave them out
    # (their count is stated) so the figure stays readable at README width.
    hidden = {n["id"] for n in graph["nodes"] if n["kind"] == "snapshot" and "rows" not in n}
    nodes = {n["id"]: n for n in graph["nodes"] if n["id"] not in hidden}
    edges = [
        (e["from"], e["to"], e["relation"])
        for e in graph["edges"]
        if e["from"] not in hidden and e["to"] not in hidden
    ]
    rank: dict[str, int] = dict.fromkeys(nodes, 0)
    for _ in nodes:  # longest-path layering; the graph is a small DAG
        for a, b, _rel in edges:
            rank[b] = max(rank[b], rank[a] + 1)
    cols: dict[int, list[str]] = {}
    for nid in sorted(nodes, key=lambda k: (rank[k], nodes[k]["kind"], k)):
        cols.setdefault(rank[nid], []).append(nid)
    # barycentre ordering, right to left: place each node near its successors
    index: dict[str, float] = {}
    for c in sorted(cols, reverse=True):

        def key(nid: str) -> tuple[float, str, str]:
            succ = [index[b] for a, b, _ in edges if a == nid and b in index]
            return (sum(succ) / len(succ) if succ else 0.0, nodes[nid]["kind"], nid)

        cols[c].sort(key=key)
        for i, nid in enumerate(cols[c]):
            index[nid] = i
    bw, bh, gap_x, gap_y, left, top = 164, 58, 30, 22, 16, 64
    ncols = max(cols) + 1
    w = left * 2 + ncols * bw + (ncols - 1) * gap_x
    tallest = max(len(v) for v in cols.values())
    h = top + tallest * (bh + gap_y) + 40
    pos: dict[str, tuple[float, float]] = {}
    for c, ids in cols.items():
        col_h = len(ids) * bh + (len(ids) - 1) * gap_y
        y0 = top + (tallest * (bh + gap_y) - gap_y - col_h) / 2
        for i, nid in enumerate(ids):
            pos[nid] = (left + c * (bw + gap_x), y0 + i * (bh + gap_y))
    root = graph["root"]
    parts = svg_open(
        w,
        h,
        "Lineage of the deployed model bundle (measured, from the demo run's registry)",
        f"Registry lineage of bundle {root}: snapshots and the feature set feed the training "
        "dataset and the online generation; the dataset feeds the training run, the run is "
        "packaged as the bundle, and the deployment pointer serves that bundle with the "
        f"current generation. {len(nodes)} nodes, {len(edges)} edges, "
        f"{len(graph['problems'])} problems.",
    )
    parts.append(text(16, 24, "Lineage of the deployed model (measured: registry manifests "
                      "of the demo run)", size=14, font_weight="600"))  # fmt: skip
    parts.append(text(16, 44, f"Every arrow is a recorded manifest reference; integrity "
                      f"problems found: {len(graph['problems'])}; {len(hidden)} earlier snapshots "
                      "in the parent chain not drawn", "ink2", 11))  # fmt: skip
    for a, b, rel in edges:
        ax, ay = pos[a]
        bx, by = pos[b]
        x1, y1, x2, y2 = ax + bw, ay + bh / 2, bx - 2, by + bh / 2
        between = [pos[n][1] + bh for n in nodes if rank[a] < rank[n] < rank[b]]
        if between:  # skips columns: run along a lane under the boxes in between
            lane = max([*between, y1, y2]) + 14
            d = (
                f"M{x1:.1f},{y1:.1f} C{x1 + 24:.1f},{y1:.1f} {x1 + 24:.1f},{lane:.1f} "
                f"{x1 + 48:.1f},{lane:.1f} L{x2 - 48:.1f},{lane:.1f} "
                f"C{x2 - 24:.1f},{lane:.1f} {x2 - 24:.1f},{y2:.1f} {x2:.1f},{y2:.1f}"
            )
        else:
            mx = (x1 + x2) / 2
            d = f"M{x1:.1f},{y1:.1f} C{mx:.1f},{y1:.1f} {mx:.1f},{y2:.1f} {x2:.1f},{y2:.1f}"
        parts.append(
            f'<path class="edge" d="{d}" stroke-width="1.3" marker-end="url(#arr)">'
            f"<title>{escape(rel)}</title></path>"
        )
    for nid, n in nodes.items():
        x, y = pos[nid]
        cls = {"generation": "box2", "dataset": "box1", "training_run": "box1",
               "bundle": "box1"}.get(n["kind"], "box")  # fmt: skip
        parts.append(
            f'<rect class="{cls}" x="{x:.1f}" y="{y:.1f}" width="{bw}" height="{bh}" rx="8" '
            f'stroke-width="1.5"><title>{escape(nid)}</title></rect>'
        )
        parts.append(text(x + 10, y + 19, KIND_LABEL.get(n["kind"], n["kind"]), "ink", 12,
                          font_weight="600"))  # fmt: skip
        parts.append(text(x + 10, y + 35, nid if len(nid) <= 24 else nid[:23] + "…", "ink2", 10))
        parts.append(text(x + 10, y + 50, _node_detail(n), "ink2", 10))
    parts.append("</svg>")
    return "\n".join(parts)


def _drift_rows(report: dict[str, Any], name: str) -> dict[str, float]:
    return {
        c["feature"]: float(c["value"])
        for c in report["checks"]
        if c["category"] == "drift" and c["name"] == name
    }


def _thresholds(report: dict[str, Any], name: str) -> tuple[float, float]:
    spec = next(c["threshold"] for c in report["checks"] if c["name"] == name)
    warn, alert = (float(v) for v in re.findall(r">=([0-9.]+)", spec))
    return warn, alert


def drift_svg(control: dict[str, Any], drifted: dict[str, Any]) -> str:
    w = 760
    left, right, row_h = 200, 70, 22
    panels = []
    for name, label in (("psi", "PSI, numeric features"), ("tvd", "TVD, categorical features")):
        a, b = _drift_rows(control, name), _drift_rows(drifted, name)
        feats = sorted(a, key=lambda f: -b.get(f, 0.0))
        panels.append((name, label, feats, a, b, _thresholds(drifted, name)))
    h = 92 + sum(44 + row_h * len(p[2]) + 26 for p in panels) + 20
    parts = svg_open(
        w,
        h,
        "Feature drift: no-shift control versus the window after injected drift (measured)",
        "Population stability index for numeric features and total variation distance for "
        "categorical features, per feature, for the demo's no-shift control window and for "
        "the window after drift was injected. Dashed lines mark the warn and alert "
        "thresholds. Synthetic data.",
    )
    parts.append(text(16, 24, "Feature drift on the demo's online generations (measured, "
                      "synthetic)", size=14, font_weight="600"))  # fmt: skip
    c_lbl = f"control, {control['now'][:10]}: {control['status']}"
    d_lbl = f"after injected drift, {drifted['now'][:10]}: {drifted['status']}"
    parts.append('<circle class="s1" cx="22" cy="44" r="5"/>')
    parts.append(text(32, 48, c_lbl, "ink2", 12))
    parts.append('<circle class="s2" cx="300" cy="44" r="5"/>')
    parts.append(text(310, 48, d_lbl, "ink2", 12))
    y = 92
    plot_w = w - left - right
    for _name, label, feats, a, b, (warn, alert) in panels:
        vmax_data = max([*a.values(), *b.values(), alert])
        ticks, dec = nice_ticks(vmax_data * 1.05)
        vmax = ticks[-1]

        def xv(v: float, vmax: float = vmax) -> float:
            return left + plot_w * v / vmax

        parts.append(text(16, y - 8, label, "ink", 12, font_weight="600"))
        y0, y1 = y, y + row_h * len(feats)
        for t in ticks:
            parts.append(
                f'<line class="grid" x1="{xv(t):.1f}" x2="{xv(t):.1f}" y1="{y0}" y2="{y1}"/>'
            )
            parts.append(text(xv(t), y1 + 14, f"{t:.{dec}f}", "ink2", 10, text_anchor="middle"))
        for value, tag in ((warn, "warn"), (alert, "alert")):
            parts.append(
                f'<line class="axis" x1="{xv(value):.1f}" x2="{xv(value):.1f}" y1="{y0 - 4}" '
                f'y2="{y1}" stroke-width="1.5" stroke-dasharray="4 3"/>'
            )
            parts.append(text(xv(value) + 3, y0 - 6, f"{tag} {value:g}", "ink2", 10))
        for i, f in enumerate(feats):
            cy = y0 + row_h * i + row_h / 2
            parts.append(text(left - 10, cy + 4, f, "ink", 11, text_anchor="end"))
            va, vb = a[f], b.get(f, 0.0)
            parts.append(
                f'<line class="stn" x1="{xv(va):.1f}" x2="{xv(vb):.1f}" y1="{cy:.1f}" '
                f'y2="{cy:.1f}" stroke-width="2"/>'
            )
            parts.append(
                f'<circle class="s1" cx="{xv(va):.1f}" cy="{cy:.1f}" r="5">'
                f"<title>{escape(f)} control {va:g}</title></circle>"
            )
            parts.append(
                f'<circle class="s2" cx="{xv(vb):.1f}" cy="{cy:.1f}" r="5">'
                f"<title>{escape(f)} after drift {vb:g}</title></circle>"
            )
            if vb >= warn:
                parts.append(text(xv(vb) + 9, cy + 4, f"{vb:.2f}", "ink", 11, font_weight="600"))
        y = y1 + 26 + 44
    parts.append("</svg>")
    return "\n".join(parts)


# --------------------------------------------------------------- driver
def run_demo() -> tuple[dict[str, Any], Any]:
    from featureops.config import load_config
    from featureops.demo.run import run_demo as demo

    cfg_text = (ROOT / "configs" / "demo.yaml").read_text(encoding="utf-8")
    cfg_text = re.sub(r"^root: .*$", f"root: {WORKSPACE.as_posix()}", cfg_text, flags=re.M)
    cfg_text = re.sub(
        r"^feature_repo: .*$", f"feature_repo: {(ROOT / 'feature_repo').as_posix()}", cfg_text,
        flags=re.M,
    )  # fmt: skip
    WORKSPACE.parent.mkdir(parents=True, exist_ok=True)
    cfg_path = WORKSPACE.parent / "assets-demo.yaml"
    cfg_path.write_text(cfg_text, encoding="utf-8", newline="\n")
    cfg = load_config(cfg_path)
    summary = demo(cfg, reset=True, log=lambda s: None)
    return summary, cfg


def main() -> int:
    from featureops.lineage import lineage_graph

    summary, cfg = run_demo()
    p = summary.pop("_platform")
    deployment = p.registry.get_pointer("deployment:default")
    graph = lineage_graph(p, deployment.value)
    mon = summary["monitoring"]
    reports_dir = p.ws.results_dir / "monitoring"
    control = json.loads((reports_dir / mon["control_g1"]["report_id"] / "report.json").read_text())
    drifted = json.loads(
        (reports_dir / mon["drift_report"]["report_id"] / "report.json").read_text()
    )
    ASSETS.mkdir(parents=True, exist_ok=True)
    figures = {
        "architecture.svg": architecture_svg(),
        "point_in_time.svg": point_in_time_svg(),
        "lineage.svg": lineage_svg(graph),
        "drift.svg": drift_svg(control, drifted),
    }
    for name, svg in figures.items():
        (ASSETS / name).write_text(svg + "\n", encoding="utf-8", newline="\n")
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False
    ).stdout.strip()
    command = "uv run python scripts/render_assets.py"
    demo_source = {
        "command": command,
        "runs": "featureops demo run --reset (in-process, workspace .featureops/assets-demo)",
        "config": "configs/demo.yaml (root replaced)",
        "seed": cfg.seed,
        "synthetic_data": True,
        "commit": commit,
    }
    bench_dir = f"results/bench/{BENCH_RUN}"
    manifest = {
        "generated_by": command,
        "assets": [
            {
                "file": "docs/assets/architecture.svg",
                "kind": "conceptual",
                "description": "Components and data flow; not a measured run.",
                "source": {"command": command},
            },
            {
                "file": "docs/assets/point_in_time.svg",
                "kind": "conceptual",
                "description": "One observation of the hand-written point-in-time fixture.",
                "source": {
                    "command": command,
                    "fixture": "tests/oracle/test_point_in_time.py::HAND_EVENTS, observation o1",
                    "asserted_by": "test_hand_written_temporal_semantics",
                },
            },
            {
                "file": "docs/assets/lineage.svg",
                "kind": "measured",
                "description": "Registry lineage of the deployed bundle after the demo.",
                "source": {
                    **demo_source,
                    "bundle_id": deployment.value,
                    "nodes": len(graph["nodes"]),
                    "edges": len(graph["edges"]),
                    "problems": len(graph["problems"]),
                },
            },
            {
                "file": "docs/assets/drift.svg",
                "kind": "measured",
                "description": "Per-feature drift scores, no-shift control vs injected drift.",
                "source": {
                    **demo_source,
                    "reference_id": mon["reference_id"],
                    "control_report_id": control["report_id"],
                    "drift_report_id": drifted["report_id"],
                },
            },
            *(
                {
                    "file": f"{bench_dir}/{name}",
                    "kind": "measured",
                    "description": desc,
                    "source": {
                        "command": "uv run featureops bench run --profile small "
                        "--profile medium --repeats 3",
                        "run_id": BENCH_RUN,
                        "manifest": f"{bench_dir}/manifest.json",
                        "synthetic_data": True,
                    },
                }
                for name, desc in (
                    ("offline_retrieval.svg", "Median point-in-time retrieval time."),
                    ("http_latency.svg", "Loopback POST /v1/predict latency by concurrency."),
                )
            ),
        ],
    }
    (ASSETS / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    facts = {
        "bundle_id": deployment.value,
        "dataset_rows": summary["dataset"]["rows"],
        "oracle_recheck": summary["dataset"]["audit"]["oracle_recheck"],
        "parity_g1": summary["parity_g1"],
        "model_b1_test": summary["model_b1"]["test"],
        "model_b1_baseline": summary["model_b1"]["test_baseline"],
        "negative_controls": {
            k: {kk: vv for kk, vv in v.items() if kk != "dataset_id"}
            for k, v in summary["negative_controls"].items()
        },
        "monitoring": {"control": control["status"], "drifted": drifted["status"]},
    }
    print(json.dumps(facts, indent=2, default=str))
    shutil.rmtree(WORKSPACE, ignore_errors=True)
    (WORKSPACE.parent / "assets-demo.yaml").unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
