"""Filesystem helpers.

``atomic_replace`` wraps :func:`os.replace` (an atomic rename on the same
volume). On Windows a rename fails with ``PermissionError`` while another
process (an antivirus or search indexer) briefly holds a handle on a file that
was just written; this was observed on the development host during demo runs.
The rename is retried with bounded backoff for that case only, then the
original error is raised. Atomicity is unchanged: the rename either happens or
not.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path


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
