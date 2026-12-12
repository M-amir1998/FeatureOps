from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from featureops import fsutil


def test_atomic_replace_retries_permission_errors_on_windows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src, dst = tmp_path / "a", tmp_path / "b"
    src.write_text("x")
    calls = {"n": 0}
    real = os.replace

    def flaky(a: Path, b: Path) -> None:
        calls["n"] += 1
        if calls["n"] < 3:
            raise PermissionError("held by another process")
        real(a, b)

    monkeypatch.setattr(fsutil.os, "replace", flaky)
    monkeypatch.setattr(fsutil.sys, "platform", "win32")
    monkeypatch.setattr(fsutil.time, "sleep", lambda _s: None)
    fsutil.atomic_replace(src, dst)
    assert calls["n"] == 3 and dst.read_text() == "x" and not src.exists()


def test_atomic_replace_gives_up_and_never_retries_elsewhere(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def always(a: Path, b: Path) -> None:
        raise PermissionError("denied")

    monkeypatch.setattr(fsutil.os, "replace", always)
    monkeypatch.setattr(fsutil.time, "sleep", lambda _s: None)
    monkeypatch.setattr(fsutil.sys, "platform", "win32")
    with pytest.raises(PermissionError):
        fsutil.atomic_replace(tmp_path / "a", tmp_path / "b", attempts=3)
    calls = {"n": 0}

    def count(a: Path, b: Path) -> None:
        calls["n"] += 1
        raise PermissionError("denied")

    monkeypatch.setattr(fsutil.os, "replace", count)
    monkeypatch.setattr(fsutil.sys, "platform", "linux")
    with pytest.raises(PermissionError):
        fsutil.atomic_replace(tmp_path / "a", tmp_path / "b")
    assert calls["n"] == 1  # real permission problems on POSIX are not retried
    assert sys.platform  # keep the real module attribute referenced
