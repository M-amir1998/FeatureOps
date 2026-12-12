from __future__ import annotations

import datetime as dt
import subprocess
import sys
from pathlib import Path

import pytest

from featureops.config import load_config
from featureops.errors import InvalidInputError, LockTimeoutError, PathPolicyError
from featureops.hashing import canonical_json, content_digest, short_id
from featureops.locking import WriterLock
from featureops.paths import Workspace, safe_join, validate_identifier
from featureops.timeutil import (
    FixedClock,
    from_us,
    iso,
    parse_duration,
    parse_utc,
    to_us,
)

REPO = Path(__file__).resolve().parents[2]


def test_parse_utc_rejects_naive_and_normalizes_offsets() -> None:
    with pytest.raises(InvalidInputError):
        parse_utc("2026-01-01T00:00:00")
    a = parse_utc("2026-01-01T02:00:00+02:00")
    b = parse_utc("2026-01-01T00:00:00Z")
    assert a == b and a.tzinfo == dt.UTC
    assert iso(a) == "2026-01-01T00:00:00.000000Z"


def test_epoch_micro_roundtrip() -> None:
    t = parse_utc("2026-03-04T05:06:07.123456Z")
    assert from_us(to_us(t)) == t


@pytest.mark.parametrize(
    ("text", "seconds"), [("1s", 1), ("30m", 1800), ("24h", 86400), ("7d", 604800)]
)
def test_durations(text: str, seconds: int) -> None:
    assert parse_duration(text).total_seconds() == seconds


@pytest.mark.parametrize("bad", ["0d", "7", "7w", "-1d", "1.5h", "", "99999999d"])
def test_bad_durations(bad: str) -> None:
    with pytest.raises(InvalidInputError):
        parse_duration(bad)


def test_canonical_json_is_order_independent() -> None:
    assert canonical_json({"b": 1, "a": [1, 2]}) == canonical_json({"a": [1, 2], "b": 1})
    assert content_digest({"x": 1}) != content_digest({"x": 2})
    assert short_id("fs", {"x": 1}).startswith("fs_")
    with pytest.raises(ValueError):
        canonical_json({"x": float("nan")})


@pytest.mark.parametrize("bad", ["Name", "1abc", "a-b", "a b", "x" * 70, "", "drop;table"])
def test_identifier_validation(bad: str) -> None:
    with pytest.raises(InvalidInputError):
        validate_identifier(bad)


def test_safe_join_blocks_traversal(tmp_path: Path) -> None:
    assert safe_join(tmp_path, "a", "b.txt") == (tmp_path / "a" / "b.txt").resolve()
    for bad in ["..", "../x", "a/../../x", "/etc/passwd", "C:\\x", "a\\..\\..\\x"]:
        with pytest.raises(PathPolicyError):
            safe_join(tmp_path, bad)


def test_workspace_layout(tmp_path: Path) -> None:
    ws = Workspace.create(tmp_path / "ws")
    assert ws.sources_dir.is_dir() and ws.staging_dir.is_dir()
    p = ws.resolve("sources/x/y.parquet")
    assert ws.rel(p) == "sources/x/y.parquet"


def test_fixed_clock() -> None:
    c = FixedClock(parse_utc("2026-01-01T00:00:00Z"))
    c.advance(dt.timedelta(hours=1))
    assert c.now() == parse_utc("2026-01-01T01:00:00Z")


def test_writer_lock_excludes_second_process(tmp_path: Path) -> None:
    lock_path = tmp_path / "w.lock"
    code = (
        "import sys; from pathlib import Path; from featureops.locking import WriterLock;"
        "from featureops.errors import LockTimeoutError\n"
        "try:\n"
        f"  WriterLock(Path(r'{lock_path}'), timeout_s=0.2).acquire(); print('acquired')\n"
        "except LockTimeoutError: print('blocked')"
    )
    with WriterLock(lock_path):
        out = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=True
        )
        assert out.stdout.strip() == "blocked"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "acquired"


def test_writer_lock_timeout_type(tmp_path: Path) -> None:
    assert issubclass(LockTimeoutError, Exception)
    lock = WriterLock(tmp_path / "x.lock")
    with lock, lock:  # re-entrant on same object
        pass


def test_writer_lock_reentrant_per_thread_across_objects(tmp_path: Path) -> None:
    import threading

    from featureops.locking import writer_lock_is_free

    path = tmp_path / "w.lock"
    outer = WriterLock(path)
    results: list[str] = []

    def other_thread() -> None:
        try:
            lk = WriterLock(path, timeout_s=0.2)
            lk.acquire()
            lk.release()
            results.append("acquired")
        except LockTimeoutError:
            results.append("blocked")

    with outer:
        with WriterLock(path):  # e.g. a task inside a pipeline run
            pass
        assert outer.held
        th = threading.Thread(target=other_thread)
        th.start()
        th.join()
    assert results == ["blocked"]
    assert writer_lock_is_free(path)
    th = threading.Thread(target=other_thread)
    th.start()
    th.join()
    assert results == ["blocked", "acquired"]


def test_demo_config_loads() -> None:
    cfg = load_config(REPO / "configs" / "demo.yaml")
    assert cfg.duckdb.threads == 2
    assert cfg.root.is_absolute()
