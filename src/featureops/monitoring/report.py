"""Render and persist monitoring reports (JSON, Markdown, self-contained HTML).

The HTML report is static: no scripts, no external assets, every dynamic
string escaped. Its one chart is a horizontal bar chart of PSI per numeric
feature (single hue, threshold reference lines). TVD is on a different scale,
so it stays in the table rather than sharing the axis. Status is always shown
as icon + label, never by color alone; the table is the accessible view of
every number in the chart.
"""

from __future__ import annotations

import html
import json
from typing import TYPE_CHECKING, Any

from featureops.hashing import canonical_json

if TYPE_CHECKING:
    from featureops.monitoring.monitor import MonitorReport
    from featureops.platform import Platform

ICON = {"ok": "✓", "warn": "▲", "alert": "✕", "insufficient_data": "?"}
LABEL = {"ok": "ok", "warn": "warn", "alert": "alert", "insufficient_data": "insufficient data"}


def _fmt(v: Any) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


def render_markdown(r: MonitorReport) -> str:
    lines = [
        f"# Monitoring report `{r.report_id}`",
        "",
        "Synthetic data. Thresholds come from the workspace configuration.",
        "",
        f"- Overall status: **{LABEL[r.status]}** "
        f"({', '.join(f'{k}={v}' for k, v in r.counts.items())})",
        f"- Feature set: `{r.feature_set}`",
        f"- Evaluated at: {r.now}",
        f"- Current window: {r.current['kind']} `{r.current['id']}` "
        f"({r.current.get('rows')} rows, as of {r.current.get('as_of', '-')})",
        f"- Reference: `{r.reference['reference_id']}` from {r.reference['window']['kind']} "
        f"`{r.reference['window']['id']}` split `{r.reference['window']['split']}` "
        f"({r.reference['rows']} rows)",
    ]
    for w in r.reference.get("warnings", []):
        lines.append(f"- Reference warning: {w}")
    lines += [
        "",
        "| category | check | feature | status | value | threshold |",
        "|---|---|---|---|---|---|",
    ]
    for c in r.checks:
        lines.append(
            f"| {c.category} | {c.name} | {c.feature or '-'} | {ICON[c.status]} {LABEL[c.status]} "
            f"| {_fmt(c.value)} | {c.threshold} |"
        )
    return "\n".join(lines) + "\n"


_CSS = """
.viz-root{color-scheme:light;--surface-1:#ffffff;--page:#f9f9f9;--text-primary:#191919;
--text-secondary:#666666;--grid:#e7e7e7;--axis:#c2c2c2;--series-1:#257de0;
--good:#0aac23;--warning:#fbb315;--critical:#dc3c3d;--border:rgba(11,11,11,0.10);
font-family:system-ui,-apple-system,"Segoe UI",sans-serif;color:var(--text-primary);
background:var(--page);margin:0;padding:24px}
@media (prefers-color-scheme: dark){:root:where(:not([data-theme="light"])) .viz-root{
color-scheme:dark;--surface-1:#191919;--page:#0b0b0b;--text-primary:#efefef;
--text-secondary:#9c9c9c;--grid:#303030;--axis:#474747;--series-1:#338ced;
--border:rgba(255,255,255,0.10)}}
.card{background:var(--surface-1);border:1px solid var(--border);border-radius:8px;
padding:16px 20px;margin:0 0 16px;max-width:1040px}
h1{font-size:20px;margin:0 0 4px}h2{font-size:15px;margin:0 0 8px}
.sub{color:var(--text-secondary);font-size:13px;margin:0 0 12px}
table{border-collapse:collapse;width:100%;font-size:13px}
th,td{text-align:left;padding:5px 8px;border-bottom:1px solid var(--grid)}
th{color:var(--text-secondary);font-weight:600}
td.num{font-variant-numeric:tabular-nums;text-align:right}
.st{white-space:nowrap}.dot{display:inline-block;width:9px;height:9px;border-radius:50%;
margin-right:6px;vertical-align:baseline}
.ok .dot{background:var(--good)}.warn .dot{background:var(--warning)}
.alert .dot{background:var(--critical)}.insufficient_data .dot{background:var(--axis)}
svg text{fill:var(--text-primary);font-size:12px}
svg .muted{fill:var(--text-secondary)}
"""


def _bar_path(x0: float, y: float, w: float, h: float, r: float = 4.0) -> str:
    if w <= r:
        return f"M{x0:.1f},{y:.1f}h{w:.1f}v{h:.1f}h{-w:.1f}z"
    return (
        f"M{x0:.1f},{y:.1f}h{w - r:.1f}a{r},{r} 0 0 1 {r},{r}v{h - 2 * r:.1f}"
        f"a{r},{r} 0 0 1 {-r},{r}h{-(w - r):.1f}z"
    )


def psi_chart_svg(r: MonitorReport, psi_warn: float, psi_alert: float) -> str:
    rows = sorted(
        (c for c in r.checks if c.category == "drift" and c.name == "psi"),
        key=lambda c: (-float(c.value or 0), str(c.feature)),
    )
    if not rows:
        return ""
    label_w, plot_w, bar_h, gap, top = 190, 560, 16, 10, 28
    vmax = max([float(c.value or 0) for c in rows] + [psi_alert * 1.3])
    height = top + len(rows) * (bar_h + gap) + 24

    def x(v: float) -> float:
        return label_w + plot_w * (v / vmax)

    parts = [
        f'<svg role="img" aria-labelledby="psi-title" width="{label_w + plot_w + 90}" '
        f'height="{height}" viewBox="0 0 {label_w + plot_w + 90} {height}">',
        '<title id="psi-title">Population stability index per numeric feature, '
        "current window vs frozen reference</title>",
    ]
    for i, c in enumerate(rows):
        y = top + i * (bar_h + gap)
        v = float(c.value or 0)
        name = html.escape(str(c.feature))
        tip = html.escape(f"{c.feature}: PSI {v:.4f} ({LABEL[c.status]})")
        parts.append(f'<text x="{label_w - 8}" y="{y + bar_h - 4}" text-anchor="end">{name}</text>')
        parts.append(
            f'<path d="{_bar_path(label_w, y, max(x(v) - label_w, 1.0), bar_h)}" '
            f'fill="var(--series-1)"><title>{tip}</title></path>'
        )
        if c.status in ("warn", "alert"):  # selective direct labels
            parts.append(f'<text x="{x(v) + 6:.1f}" y="{y + bar_h - 4}">{v:.3f}</text>')
    base_y = top - 6
    end_y = top + len(rows) * (bar_h + gap) - gap + 6
    parts.append(
        f'<line x1="{label_w}" y1="{base_y}" x2="{label_w}" y2="{end_y}" '
        'stroke="var(--axis)" stroke-width="1"/>'
    )
    for name, thr in (("warn", psi_warn), ("alert", psi_alert)):
        xx = x(thr)
        parts.append(
            f'<line x1="{xx:.1f}" y1="{base_y}" x2="{xx:.1f}" y2="{end_y}" '
            'stroke="var(--text-secondary)" stroke-width="1.5" stroke-dasharray="6 4">'
            f"<title>{name} threshold {thr:g}</title></line>"
        )
        parts.append(
            f'<text class="muted" x="{xx:.1f}" y="{base_y - 6}" text-anchor="middle">'
            f"{name} {thr:g}</text>"
        )
    parts.append("</svg>")
    return "".join(parts)


def render_html(r: MonitorReport, psi_warn: float, psi_alert: float) -> str:
    e = html.escape
    warn_html = "".join(
        f'<p class="sub">Reference warning: {e(w)}</p>' for w in r.reference.get("warnings", [])
    )
    rows = "".join(
        "<tr>"
        f"<td>{e(c.category)}</td><td>{e(c.name)}</td><td>{e(c.feature or '-')}</td>"
        f'<td class="st {e(c.status)}"><span class="dot"></span>{ICON[c.status]} '
        f"{e(LABEL[c.status])}</td>"
        f'<td class="num">{e(_fmt(c.value))}</td><td>{e(c.threshold)}</td>'
        "</tr>"
        for c in r.checks
    )
    counts = ", ".join(f"{e(LABEL[k])}: {v}" for k, v in r.counts.items())
    chart = psi_chart_svg(r, psi_warn, psi_alert)
    return (
        '<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
        f"<title>FeatureOps monitoring {e(r.report_id)}</title><style>{_CSS}</style></head>"
        '<body class="viz-root">'
        f'<div class="card"><h1>Monitoring report <code>{e(r.report_id)}</code></h1>'
        f'<p class="sub">Synthetic data · feature set <code>{e(r.feature_set)}</code> · '
        f"evaluated at {e(r.now)}</p>"
        f'<p class="st {e(r.status)}"><span class="dot"></span>{ICON[r.status]} overall '
        f"<strong>{e(LABEL[r.status])}</strong> ({counts})</p>"
        f'<p class="sub">Current: {e(r.current["kind"])} <code>{e(str(r.current["id"]))}</code>, '
        f"{e(str(r.current.get('rows')))} rows, as of {e(str(r.current.get('as_of', '-')))}. "
        f"Reference: <code>{e(r.reference['reference_id'])}</code> "
        f"({e(r.reference['window']['kind'])} <code>{e(r.reference['window']['id'])}</code>, "
        f"split {e(r.reference['window']['split'])}, {e(str(r.reference['rows']))} rows).</p>"
        f"{warn_html}</div>"
        + (
            '<div class="card"><h2>PSI by numeric feature</h2>'
            '<p class="sub">Frozen reference bins; dashed lines are the warn and alert '
            f"thresholds. Values are labeled where a threshold is crossed.</p>{chart}</div>"
            if chart
            else ""
        )
        + '<div class="card"><h2>All checks</h2><table><thead><tr><th>category</th>'
        "<th>check</th><th>feature</th><th>status</th><th>value</th><th>threshold</th>"
        f"</tr></thead><tbody>{rows}</tbody></table></div></body></html>\n"
    )


def write_report(p: Platform, r: MonitorReport) -> dict[str, str]:
    from featureops.monitoring.monitor import REPORT_KIND

    s = p.cfg.monitoring
    out_dir = p.ws.results_dir / "monitoring" / r.report_id
    out_dir.mkdir(parents=True, exist_ok=True)
    data = r.to_dict()
    (out_dir / "report.json").write_text(
        json.dumps(json.loads(canonical_json(data)), indent=2), encoding="utf-8"
    )
    (out_dir / "report.md").write_text(render_markdown(r), encoding="utf-8")
    (out_dir / "report.html").write_text(render_html(r, s.psi_warn, s.psi_alert), encoding="utf-8")
    paths = {k: p.ws.rel(out_dir / f"report.{k}") for k in ("json", "md", "html")}
    summary = {
        "report_id": r.report_id,
        "status": r.status,
        "counts": r.counts,
        "now": r.now,
        "current": r.current,
        "reference_id": r.reference["reference_id"],
        "alerts": [
            {"category": c.category, "name": c.name, "feature": c.feature, "value": c.value}
            for c in r.alerts()
        ],
        "paths": paths,
    }
    with p.registry.tx() as tx:
        if tx.put_object(REPORT_KIND, r.report_id, summary, name=r.feature_set):
            tx.audit("monitor.run", r.report_id, {"status": r.status, "alerts": len(r.alerts())})
    return paths
