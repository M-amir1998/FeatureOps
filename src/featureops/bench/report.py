"""Benchmark outputs: manifest, flat CSV, Markdown tables and two SVG charts.

Charts are plain SVG (no plotting dependency) with light/dark colors from a
validated palette (slot 1 blue, slot 2 orange), values directly labelled,
and a legend whenever there are two series.
"""

from __future__ import annotations

import csv
import io
import json
import math
from html import escape
from pathlib import Path
from typing import Any

LIGHT = {"s1": "#257de0", "s2": "#f47230", "ink": "#191919", "ink2": "#666666",
         "grid": "#e7e7e7", "axis": "#c2c2c2", "bg": "#ffffff"}  # fmt: skip
DARK = {"s1": "#338ced", "s2": "#e76624", "ink": "#efefef", "ink2": "#9c9c9c",
        "grid": "#303030", "axis": "#474747", "bg": "#191919"}  # fmt: skip
FONT = "system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif"


def _style() -> str:
    def block(c: dict[str, str]) -> str:
        return (
            f".bg{{fill:{c['bg']}}} .s1{{fill:{c['s1']};stroke:{c['s1']}}} "
            f".s2{{fill:{c['s2']};stroke:{c['s2']}}} .ink{{fill:{c['ink']}}} "
            f".ink2{{fill:{c['ink2']}}} .grid{{stroke:{c['grid']}}} .axis{{stroke:{c['axis']}}}"
        )

    return (
        f"<style>text{{font-family:{FONT}}} {block(LIGHT)} "
        f"@media (prefers-color-scheme: dark){{{block(DARK)}}}</style>"
    )


def nice_ticks(vmax: float, target: int = 4) -> tuple[list[float], int]:
    """Round axis ticks (1/2/2.5/5 x 10^k steps) covering ``vmax``; returns (ticks, decimals)."""
    if vmax <= 0:
        return [0.0, 1.0], 0
    raw = vmax / target
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    count = math.ceil(vmax / step - 1e-9)
    decimals = max(0, -math.floor(math.log10(step))) if step < 1 else (1 if step % 1 else 0)
    return [round(i * step, 10) for i in range(count + 1)], decimals


def flatten(prefix: str, value: Any, out: list[tuple[str, Any]]) -> None:
    if isinstance(value, dict):
        for k, v in value.items():
            flatten(f"{prefix}.{k}" if prefix else str(k), v, out)
    elif isinstance(value, list):
        if all(isinstance(v, int | float) for v in value):
            out.append((prefix, ";".join(str(v) for v in value)))
        else:
            for i, v in enumerate(value):
                flatten(f"{prefix}[{i}]", v, out)
    else:
        out.append((prefix, value))


def metrics_csv(results: dict[str, dict[str, Any]]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["profile", "metric", "value"])
    for profile, res in results.items():
        rows: list[tuple[str, Any]] = []
        flatten("", res, rows)
        for k, v in rows:
            w.writerow([profile, k, v])
    return buf.getvalue()


def _bar_chart(results: dict[str, dict[str, Any]]) -> str | None:
    """Median offline retrieval seconds per profile: default vs small batches."""
    rows = [
        (name, r["offline"]["retrieval"]["median_s"],
         r["offline"].get("retrieval_small_batches", {}).get("median_s"))
        for name, r in results.items() if "offline" in r
    ]  # fmt: skip
    if not rows:
        return None
    w, h, left, right, top, bottom = 640, 300, 64, 24, 64, 48
    ticks, dec = nice_ticks(max(max(a, b or 0) for _, a, b in rows) * 1.08)
    vmax = ticks[-1]
    plot_w, plot_h = w - left - right, h - top - bottom
    group = plot_w / len(rows)
    bw = min(56.0, group / 3)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" '
        f'height="{h}" role="img" aria-labelledby="t d">',
        _style(),
        '<title id="t">Offline point-in-time retrieval time by profile</title>',
        '<desc id="d">Median seconds to retrieve features for every observation, with the '
        "default observation batch size and with 2,000-row batches. Synthetic data.</desc>",
        f'<rect class="bg" width="{w}" height="{h}"/>',
        f'<text class="ink" x="{left}" y="22" font-size="14" font-weight="600">'
        "Point-in-time retrieval, median seconds (lower is better)</text>",
    ]
    lx = left
    series = [("s1", "default batch size")]
    if any(b is not None for _, _, b in rows):
        series.append(("s2", "2,000-row batches"))
    for cls, label in series:
        parts.append(f'<rect class="{cls}" x="{lx}" y="34" width="10" height="10" rx="2"/>')
        parts.append(f'<text class="ink2" x="{lx + 14}" y="43" font-size="12">{label}</text>')
        lx += 150
    for v in ticks:
        y = top + plot_h - plot_h * v / vmax
        parts.append(
            f'<line class="grid" x1="{left}" x2="{w - right}" y1="{y:.1f}" y2="{y:.1f}" '
            'stroke-width="1"/>'
        )
        parts.append(
            f'<text class="ink2" x="{left - 8}" y="{y + 4:.1f}" font-size="11" '
            f'text-anchor="end">{v:.{dec}f}</text>'
        )
    base = top + plot_h
    for gi, (name, a, b) in enumerate(rows):
        cx = left + group * gi + group / 2
        for j, (cls, val) in enumerate((("s1", a), ("s2", b))):
            if val is None:
                continue
            x = cx - bw - 1 + j * (bw + 2)
            bh = plot_h * val / vmax
            parts.append(
                f'<path class="{cls}" d="M{x:.1f},{base:.1f} V{base - bh + 4:.1f} '
                f'q0,-4 4,-4 H{x + bw - 4:.1f} q4,0 4,4 V{base:.1f} Z" stroke-width="0">'
                f"<title>{escape(name)}: {val:.2f} s</title></path>"
            )
            parts.append(
                f'<text class="ink" x="{x + bw / 2:.1f}" y="{base - bh - 6:.1f}" '
                f'font-size="11" text-anchor="middle">{val:.2f}</text>'
            )
        obs = results[name]["offline"]["observations"]
        parts.append(
            f'<text class="ink2" x="{cx:.1f}" y="{base + 18:.1f}" font-size="12" '
            f'text-anchor="middle">{escape(name)} ({obs:,} obs)</text>'
        )
    parts.append(
        f'<line class="axis" x1="{left}" x2="{w - right}" y1="{base}" y2="{base}" '
        'stroke-width="1"/>'
    )
    parts.append("</svg>")
    return "\n".join(parts)


def _latency_chart(results: dict[str, dict[str, Any]], profile: str) -> str | None:
    """HTTP predict latency p50 and p99 vs client concurrency (loopback)."""
    levels = results.get(profile, {}).get("http", {}).get("endpoints", {}).get("predict")
    if not levels:
        return None
    w, h, left, right, top, bottom = 640, 300, 64, 96, 64, 48
    xs = [lv["concurrency"] for lv in levels]
    ticks, dec = nice_ticks(float(max(lv["p99_ms"] for lv in levels)) * 1.08)
    vmax = ticks[-1]
    plot_w, plot_h = w - left - right, h - top - bottom

    def px(i: int) -> float:
        return left + (plot_w * i / (len(xs) - 1) if len(xs) > 1 else plot_w / 2)

    def py(v: float) -> float:
        return top + plot_h - plot_h * v / vmax

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" '
        f'height="{h}" role="img" aria-labelledby="t d">',
        _style(),
        f'<title id="t">HTTP prediction latency vs concurrency ({escape(profile)})</title>',
        '<desc id="d">p50 and p99 latency in milliseconds for POST /v1/predict with one '
        "entity, over loopback 127.0.0.1, at each client concurrency. Synthetic data.</desc>",
        f'<rect class="bg" width="{w}" height="{h}"/>',
        f'<text class="ink" x="{left}" y="22" font-size="14" font-weight="600">'
        f"POST /v1/predict latency, ms ({escape(profile)}, loopback)</text>",
    ]
    lx = left
    for cls, label in (("s1", "p50"), ("s2", "p99")):
        parts.append(f'<rect class="{cls}" x="{lx}" y="34" width="10" height="10" rx="2"/>')
        parts.append(f'<text class="ink2" x="{lx + 14}" y="43" font-size="12">{label}</text>')
        lx += 70
    for v in ticks:
        y = py(v)
        parts.append(
            f'<line class="grid" x1="{left}" x2="{w - right}" y1="{y:.1f}" y2="{y:.1f}" '
            'stroke-width="1"/>'
        )
        parts.append(
            f'<text class="ink2" x="{left - 8}" y="{y + 4:.1f}" font-size="11" '
            f'text-anchor="end">{v:,.{dec}f}</text>'
        )
    for i, x in enumerate(xs):
        parts.append(
            f'<text class="ink2" x="{px(i):.1f}" y="{top + plot_h + 18:.1f}" font-size="12" '
            f'text-anchor="middle">{x} client{"s" if x > 1 else ""}</text>'
        )
    for cls, key, label in (("s1", "p50_ms", "p50"), ("s2", "p99_ms", "p99")):
        pts = " ".join(f"{px(i):.1f},{py(lv[key]):.1f}" for i, lv in enumerate(levels))
        parts.append(
            f'<polyline class="{cls}" points="{pts}" fill="none" stroke-width="2" '
            'style="fill:none"/>'
        )
        for i, lv in enumerate(levels):
            parts.append(
                f'<circle class="{cls}" cx="{px(i):.1f}" cy="{py(lv[key]):.1f}" r="4" '
                f'stroke="none"><title>{label} at {lv["concurrency"]}: '
                f"{lv[key]:.1f} ms (n={lv['n']})</title></circle>"
            )
        last = levels[-1]
        parts.append(
            f'<text class="ink" x="{px(len(levels) - 1) + 10:.1f}" '
            f'y="{py(last[key]) + 4:.1f}" font-size="12">{label} {last[key]:.1f}</text>'
        )
    base = top + plot_h
    parts.append(
        f'<line class="axis" x1="{left}" x2="{w - right}" y1="{base}" y2="{base}" '
        'stroke-width="1"/>'
    )
    parts.append("</svg>")
    return "\n".join(parts)


def _fmt(v: Any, nd: int = 2) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, float):
        return f"{v:,.{nd}f}"
    if isinstance(v, int):
        return f"{v:,}"
    return str(v)


def render_markdown(manifest: dict[str, Any], results: dict[str, dict[str, Any]]) -> str:
    env = manifest["environment"]
    cpu = env.get("cpu_at_start", {})
    lines = [
        f"# Benchmark run `{manifest['run_id']}`",
        "",
        "Synthetic data. Local measurements on one machine; not a claim about any "
        "other hardware or about production scale.",
        "",
        f"- Commit: `{(env['git'].get('commit') or 'unknown')[:12]}`"
        + (" (working tree had uncommitted changes)" if env["git"].get("dirty") else ""),
        f"- Host: {env['os']}, {env.get('cpu') or 'CPU unknown'}, "
        f"{env['logical_cpus']} logical CPUs, {env.get('ram_gib')} GiB RAM",
        f"- CPU at start: effective clock {cpu.get('effective_clock_mhz')} MHz "
        f"(base {cpu.get('base_clock_mhz')} MHz), {cpu.get('load_percent')}% total load "
        "(other applications were running; background load affects every number)",
        f"- Python {env['packages'].get('python')}, DuckDB {env['packages'].get('duckdb')}, "
        f"scikit-learn {env['packages'].get('scikit-learn')}; DuckDB "
        f"{manifest['settings']['duckdb']}; cpu_threads={manifest['settings']['cpu_threads']}",
        f"- Command: `{manifest['command']}`",
    ]
    for s in manifest.get("skipped", []):
        lines.append(f"- Skipped profile `{s['profile']}`: {s['reason']}")
    lines += ["", "## Offline point-in-time retrieval", ""]
    lines += [
        "| profile | events | snapshot files | observations | ingest s (all batches) | "
        "retrieval median s (min-max) | rows/s | 2,000-row batches: median s (batches) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, r in results.items():
        d, o = r["data"], r["offline"]
        rt = o["retrieval"]
        sb = o.get("retrieval_small_batches")
        lines.append(
            f"| {name} | {_fmt(d['snapshot_rows'])} | {d['snapshot_files']} | "
            f"{_fmt(o['observations'])} | {_fmt(d['ingest_seconds_total'])} | "
            f"{_fmt(rt['median_s'])} ({_fmt(rt['min_s'])}-{_fmt(rt['max_s'])}) | "
            f"{_fmt(rt['rows_per_s_median'], 0)} | "
            + (f"{_fmt(sb['median_s'])} ({sb['batches']}) |" if sb else "n/a |")
        )
    pit = {n: r["point_in_time"] for n, r in results.items() if "point_in_time" in r}
    if pit:
        lines += ["", "## Point-in-time correctness", ""]
        lines += [
            "| profile | observations | values compared | SQL vs oracle mismatches | "
            "SQL rows with future events | leaky join rows with future events | "
            "leaky rows disagreeing with oracle |",
            "|---|---|---|---|---|---|---|",
        ]
        for name, x in pit.items():
            lines.append(
                f"| {name} | {x['observations']} | {_fmt(x['values_compared'])} | "
                f"{x['sql_vs_oracle_mismatches']} | {x['sql_audit']['rows_with_future_events']} | "
                f"{x['leaky_join_audit']['rows_with_future_events']} | "
                f"{x['leaky_join_rows_disagreeing_with_oracle']} |"
            )
    lines += ["", "## Materialization", ""]
    lines += [
        "| profile | rows | initial s | rows/s | replay | parity values / mismatches | "
        "interrupted write: retry s |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, r in results.items():
        m = r["materialization"]
        lines.append(
            f"| {name} | {_fmt(m['initial']['rows'])} | {_fmt(m['initial']['seconds'])} | "
            f"{_fmt(m['initial']['rows_per_s'], 0)} | {m['replay']['status']} "
            f"({_fmt(m['replay']['seconds'], 3)} s) | {_fmt(m['parity']['values'])} / "
            f"{m['parity']['mismatches']} | {_fmt(m['interrupted_write']['retry_seconds'])} |"
        )
    lines += ["", "## Online lookup and prediction (in-process)", ""]
    lines += [
        "| profile | operation | n | p50 ms | p95 ms | p99 ms |",
        "|---|---|---|---|---|---|",
    ]
    for name, r in results.items():
        ops = [
            ("feature read, 1 key", r["online_lookup"]["single_key"]),
            ("feature read, 100 keys", r["online_lookup"]["batch_100"]),
        ]
        if "prediction" in r:
            ops += [
                ("predict, 1 entity", r["prediction"]["single"]),
                ("predict, 100 entities", r["prediction"]["batch_100"]),
            ]
        for label, s in ops:
            lines.append(
                f"| {name} | {label} | {s['n']} | {_fmt(s['p50_ms'])} | "
                f"{_fmt(s['p95_ms'])} | {_fmt(s['p99_ms'])} |"
            )
    http = {n: r["http"] for n, r in results.items() if "http" in r}
    if http:
        lines += ["", "## HTTP over loopback (127.0.0.1)", ""]
        lines += [
            "| profile | endpoint | clients | n | p50 ms | p95 ms | p99 ms | req/s | errors |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for name, x in http.items():
            for ep, levels in x["endpoints"].items():
                for lv in levels:
                    lines.append(
                        f"| {name} | {ep} | {lv['concurrency']} | {lv['n']} | "
                        f"{_fmt(lv['p50_ms'])} | {_fmt(lv['p95_ms'])} | {_fmt(lv['p99_ms'])} | "
                        f"{_fmt(lv['throughput_rps'], 1)} | {lv['errors']} |"
                    )
    lines += ["", "## ML lifecycle (synthetic task)", ""]
    lines += [
        "| profile | dataset rows | selected | test PR-AUC (dummy) | test ROC-AUC | "
        "dataset build s | train s (all candidates) | gates |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, r in results.items():
        ml = r["ml_lifecycle"]
        lines.append(
            f"| {name} | {_fmt(ml['dataset_rows'])} | {ml['selected_model']} | "
            f"{_fmt(ml['test']['pr_auc'], 3)} ({_fmt(ml['test_dummy_baseline']['pr_auc'], 3)}) | "
            f"{_fmt(ml['test']['roc_auc'], 3)} | {_fmt(ml['seconds']['dataset_build'])} | "
            f"{_fmt(ml['seconds']['train_all_candidates'])} | "
            f"{'passed' if ml['gates_passed'] else 'failed'} |"
        )
    lines += ["", "## Resources", ""]
    lines += ["| profile | peak RSS MiB (process) | workspace MiB |", "|---|---|---|"]
    for name, r in results.items():
        lines.append(
            f"| {name} | {_fmt(r.get('peak_rss_mib'), 1)} | "
            f"{_fmt(r['workspace_bytes'] / 2**20, 1)} |"
        )
    return "\n".join(lines) + "\n"


def write_outputs(out_dir: Path, manifest: dict[str, Any], results: dict[str, Any]) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {
        "manifest.json": json.dumps(manifest, indent=2, sort_keys=True, default=str) + "\n",
        "metrics.json": json.dumps(results, indent=2, sort_keys=True, default=str) + "\n",
        "metrics.csv": metrics_csv(results),
        "report.md": render_markdown(manifest, results),
    }
    bar = _bar_chart(results)
    if bar:
        files["offline_retrieval.svg"] = bar + "\n"
    largest_http = [n for n in results if "http" in results[n]]
    if largest_http:
        chart = _latency_chart(results, largest_http[-1])
        if chart:
            files["http_latency.svg"] = chart + "\n"
    for name, text in files.items():
        (out_dir / name).write_text(text, encoding="utf-8", newline="\n")
    return sorted(files)
