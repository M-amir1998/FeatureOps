"""Deterministic four-step scenario shared by the failure-matrix tests.

Steps, each at a fixed simulated time:

1. ``ingest``: ingest the next daily batch (new head snapshot);
2. ``materialize``: publish a generation at the new watermark;
3. ``refresh``: ingest one more batch, then run the refresh pipeline
   (verify_snapshot -> materialize -> parity);
4. ``backfill``: a 4-point, 2-chunk backfill pinned to the head snapshot.

The tests run it in-process (``raise`` failpoints), or as
``python -m tests.reliability.scenario <root> <last_step>`` in a child process
with ``exit`` failpoints (the child dies with ``os._exit(70)``). A retry runs
one hour later than the original attempt, so a converged result shows that
identity does not depend on when the recovery happens.
"""

from __future__ import annotations

import datetime as dt
import sys
from functools import cache
from pathlib import Path
from typing import Any

from featureops.demo.generator import Batch, SyntheticData, generate, source_schema
from featureops.pipelines.backfill import backfill_params, build_backfill
from featureops.pipelines.definitions import build_refresh, refresh_params
from featureops.pipelines.runner import PipelineRunner
from featureops.platform import Platform
from featureops.timeutil import FixedClock
from tests.conftest import ingest_until, make_platform, small_scenario
from tests.helpers import ts

FSV = "customer_activity@v1"
BASE_UNTIL = ts(24 * 11)
STEPS = ("ingest", "materialize", "refresh", "backfill")
RETRY_DELAY = dt.timedelta(hours=1)


@cache
def data() -> SyntheticData:
    return generate(small_scenario())


def _next_batches() -> tuple[Batch, Batch]:
    later = [b for b in data().batches if b.ingest_at > BASE_UNTIL]
    return later[0], later[1]


def open_platform(root: Path) -> Platform:
    p = make_platform(root, FixedClock(BASE_UNTIL))
    p.materializer.write_batch = 10  # several write batches, so mid_write is mid-write
    return p


def prepare_base(root: Path) -> None:
    """Workspace before step 1: 10 daily batches and one published generation."""
    p = open_platform(root)
    repo = p.repo()
    fs = repo.feature_sets[FSV]
    p.features.register(fs, repo.source_for(fs))
    ingest_until(p, data(), BASE_UNTIL)
    p.materializer.materialize(FSV)


def step_time(step: str) -> dt.datetime:
    b1, b2 = _next_batches()
    return {
        "ingest": b1.ingest_at,
        "materialize": b1.ingest_at + dt.timedelta(minutes=30),
        "refresh": b2.ingest_at + dt.timedelta(minutes=30),
        "backfill": b2.ingest_at + dt.timedelta(hours=1),
    }[step]


def backfill_spec(p: Platform) -> Any:
    params = backfill_params(p, FSV, ts(24 * 9), ts(24 * 12), step="1d", chunk_points=2)
    return build_backfill(params)


def run_step(p: Platform, step: str, *, retry: bool = False) -> Any:
    assert isinstance(p.clock, FixedClock)
    b1, b2 = _next_batches()
    at = step_time(step) + (RETRY_DELAY if retry else dt.timedelta(0))
    runner = PipelineRunner(p, sleep=lambda _s: None)
    if step == "ingest":
        p.clock.set(at)
        return p.snapshots.ingest(source_schema(), b1.table, watermark=b1.watermark)
    if step == "materialize":
        p.clock.set(at)
        return p.materializer.materialize(FSV)
    if step == "refresh":
        if p.snapshots.get_snapshot(str(p.snapshots.head(source_schema().source_id))).watermark < (
            b2.watermark
        ):  # the second batch is setup, not a crash target
            p.clock.set(b2.ingest_at)
            p.snapshots.ingest(source_schema(), b2.table, watermark=b2.watermark)
        p.clock.set(at)
        return runner.run(build_refresh(refresh_params(p, FSV)))
    if step == "backfill":
        p.clock.set(at)
        return runner.run(backfill_spec(p))
    raise ValueError(step)


def run_all(p: Platform) -> None:
    for step in STEPS:
        run_step(p, step)


def main(argv: list[str]) -> int:
    root, last = Path(argv[0]), argv[1]
    p = open_platform(root)
    for step in STEPS[: STEPS.index(last) + 1]:
        run_step(p, step)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
