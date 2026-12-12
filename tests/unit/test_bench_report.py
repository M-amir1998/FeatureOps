"""Benchmark report rendering, from a real (tiny-profile) measured result."""

from __future__ import annotations

import csv
import io
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from featureops.bench.report import metrics_csv, nice_ticks, render_markdown, write_outputs
from featureops.bench.suite import repeat_summary, summarize

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "bench_tiny_metrics.json"


def _manifest() -> dict[str, Any]:
    return {
        "run_id": "bench_test",
        "command": "featureops bench run --profile tiny --repeats 1",
        "environment": {
            "git": {"commit": "0" * 40, "dirty": False},
            "os": "Windows-11",
            "cpu": "test cpu",
            "logical_cpus": 4,
            "ram_gib": 8.0,
            "cpu_at_start": {"effective_clock_mhz": 2000, "base_clock_mhz": 1300},
            "packages": {"python": "3.12", "duckdb": "x", "scikit-learn": "y"},
        },
        "settings": {"duckdb": {"threads": 2}, "cpu_threads": 2},
        "skipped": [{"profile": "large", "reason": "requires --allow-large"}],
    }


def test_nice_ticks() -> None:
    assert nice_ticks(1682.0) == ([0, 500, 1000, 1500, 2000], 0)
    assert nice_ticks(0.64) == ([0, 0.2, 0.4, 0.6, 0.8], 1)
    assert nice_ticks(7.3)[0][-1] >= 7.3


def test_summaries() -> None:
    s = summarize([0.001, 0.002, 0.003, 0.004])
    assert s["n"] == 4 and s["p50_ms"] == 2.5 and s["max_ms"] == 4.0
    r = repeat_summary([2.0, 1.0, 3.0], rows=100)
    assert r["median_s"] == 2.0 and r["rows_per_s_median"] == 50.0 and r["repeats"] == 3


def test_report_outputs_are_complete_and_valid(tmp_path: Path) -> None:
    results = json.loads(FIXTURE.read_text(encoding="utf-8"))
    files = write_outputs(tmp_path, _manifest(), results)
    assert files == [
        "http_latency.svg",
        "manifest.json",
        "metrics.csv",
        "metrics.json",
        "offline_retrieval.svg",
        "report.md",
    ]
    md = (tmp_path / "report.md").read_text(encoding="utf-8")
    for heading in (
        "## Offline point-in-time retrieval",
        "## Point-in-time correctness",
        "## Materialization",
        "## HTTP over loopback (127.0.0.1)",
        "## ML lifecycle (synthetic task)",
    ):
        assert heading in md
    assert "Synthetic data" in md and "Skipped profile `large`" in md
    for svg in ("http_latency.svg", "offline_retrieval.svg"):
        root = ET.fromstring((tmp_path / svg).read_text(encoding="utf-8"))
        ns = "{http://www.w3.org/2000/svg}"
        assert root.find(f"{ns}title") is not None and root.find(f"{ns}desc") is not None
        assert "prefers-color-scheme: dark" in (root.find(f"{ns}style").text or "")
    rows = list(csv.reader(io.StringIO(metrics_csv(results))))
    assert rows[0] == ["profile", "metric", "value"] and len(rows) > 50
    assert render_markdown(_manifest(), results) == md
