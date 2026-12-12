"""Minimal thread-safe Prometheus-compatible metrics (text exposition format).

Labels are restricted to small, bounded value sets (endpoint, status, reason,
feature set version). Entity keys, predictions or feature values are never
used as labels.
"""

from __future__ import annotations

import threading
from collections import defaultdict

LATENCY_BUCKETS = (0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5)
_ALLOWED_LABEL_CHARS = set("abcdefghijklmnopqrstuvwxyz0123456789_@.:-/")


def _clean(value: str) -> str:
    v = value.lower()[:64]
    return "".join(c if c in _ALLOWED_LABEL_CHARS else "_" for c in v)


def _labels(labels: dict[str, str]) -> str:
    if not labels:
        return ""
    inner = ",".join(f'{k}="{_clean(v)}"' for k, v in sorted(labels.items()))
    return "{" + inner + "}"


class Metrics:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counters: dict[str, dict[str, float]] = defaultdict(dict)
        self._gauges: dict[str, dict[str, float]] = defaultdict(dict)
        self._hist: dict[str, dict[str, list[float]]] = defaultdict(dict)
        self._help: dict[str, tuple[str, str]] = {}

    def describe(self, name: str, kind: str, text: str) -> None:
        self._help[name] = (kind, text)

    def inc(self, name: str, value: float = 1.0, **labels: str) -> None:
        key = _labels(labels)
        with self._lock:
            self._counters[name][key] = self._counters[name].get(key, 0.0) + value

    def set(self, name: str, value: float, **labels: str) -> None:
        with self._lock:
            self._gauges[name][_labels(labels)] = value

    def observe(self, name: str, seconds: float, **labels: str) -> None:
        key = _labels(labels)
        with self._lock:
            data = self._hist[name].get(key)
            if data is None:
                data = [0.0] * (len(LATENCY_BUCKETS) + 2)  # buckets..., count, sum
                self._hist[name][key] = data
            for i, b in enumerate(LATENCY_BUCKETS):
                if seconds <= b:
                    data[i] += 1
            data[-2] += 1
            data[-1] += seconds

    def render(self) -> str:
        out: list[str] = []
        with self._lock:
            for name, series in sorted(self._counters.items()):
                _kind, text = self._help.get(name, ("counter", name))
                out += [f"# HELP {name} {text}", f"# TYPE {name} counter"]
                out += [f"{name}{k} {v}" for k, v in sorted(series.items())]
            for name, series in sorted(self._gauges.items()):
                _kind, text = self._help.get(name, ("gauge", name))
                out += [f"# HELP {name} {text}", f"# TYPE {name} gauge"]
                out += [f"{name}{k} {v}" for k, v in sorted(series.items())]
            for name, hseries in sorted(self._hist.items()):
                _kind, text = self._help.get(name, ("histogram", name))
                out += [f"# HELP {name} {text}", f"# TYPE {name} histogram"]
                for k, data in sorted(hseries.items()):
                    base = k[1:-1] + "," if k else ""
                    for i, b in enumerate(LATENCY_BUCKETS):
                        out.append(f'{name}_bucket{{{base}le="{b}"}} {data[i]}')
                    out.append(f'{name}_bucket{{{base}le="+Inf"}} {data[-2]}')
                    out.append(f"{name}_count{k} {data[-2]}")
                    out.append(f"{name}_sum{k} {data[-1]}")
        return "\n".join(out) + "\n"
