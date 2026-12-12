"""Filesystem helpers.

``atomic_replace`` wraps :func:`os.replace` (an atomic rename on the same
volume). On the Windows development host a directory rename of a freshly
written segment failed once with ``PermissionError`` (WinError 5) during a
demo run; the holder of the handle was not identified (a scanner or indexer
is a common cause on Windows, but that was not verified). The rename is
retried with bounded backoff for ``PermissionError`` on Windows only, then the
original error is raised. Atomicity is unchanged: the rename either happens
or not.

``ensure_free_space`` refuses a write that would leave less than a fixed
headroom free on the target volume, so an artifact write fails early with a
typed error instead of filling the disk mid-file.
"""

from __future__ import annotations

import os
import shutil
import sys
import time
from pathlib import Path

from featureops.errors import InsufficientDiskError

WRITE_HEADROOM_BYTES = 512 * 2**20


def atomic_replace(src: Path, dst: Path, *, attempts: int = 8, first_delay_s: float = 0.02) -> None:
    delay = first_delay_s
    for i in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if sys.platform != "win32" or i == attempts - 1:
                raise
            time.sleep(delay)
            delay = min(delay * 2, 0.5)


def ensure_free_space(
    path: Path, needed_bytes: int, *, headroom: int = WRITE_HEADROOM_BYTES
) -> int:
    """Raise :class:`InsufficientDiskError` unless ``needed_bytes + headroom`` are free.

    ``path`` is the directory that will receive the write (or an existing
    ancestor of it). Returns the free byte count observed.
    """
    probe = path
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    free = shutil.disk_usage(probe).free
    if free < needed_bytes + headroom:
        raise InsufficientDiskError(
            "not enough free disk space for this write",
            details={
                "needed_bytes": int(needed_bytes),
                "headroom_bytes": int(headroom),
                "free_bytes": int(free),
            },
        )
    return free
