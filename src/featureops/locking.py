"""Single-writer workspace lock.

FeatureOps supports one writer process per workspace (ingest, register,
materialize, promote, pipeline runs). Readers never take this lock. The lock
is an OS-level byte-range lock on a lock file, so it is released
automatically if the process dies.

Within one process the lock is re-entrant per path *and thread*: a pipeline
run holds it for its whole duration while its tasks (ingest, materialize)
acquire it again through their own ``WriterLock`` objects. Another thread of
the same process waits like another process would.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType

from featureops.errors import LockTimeoutError


@dataclass
class _Held:
    fd: int
    owner: int
    depth: int


_STATE = threading.Lock()
_HELD: dict[str, _Held] = {}


def _key(path: Path) -> str:
    return os.path.normcase(os.path.abspath(path))


def _try_os_lock(fd: int) -> bool:
    if sys.platform == "win32":
        import msvcrt

        try:
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            return True
        except OSError:
            return False
    import fcntl

    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False


def _os_unlock(fd: int) -> None:
    if sys.platform == "win32":
        import msvcrt

        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        fcntl.flock(fd, fcntl.LOCK_UN)


class WriterLock:
    def __init__(self, path: Path, timeout_s: float = 30.0, poll_s: float = 0.05) -> None:
        self.path = path
        self.timeout_s = timeout_s
        self.poll_s = poll_s
        self._count = 0  # acquisitions through this object

    def _try_acquire(self) -> bool:
        key = _key(self.path)
        me = threading.get_ident()
        with _STATE:
            held = _HELD.get(key)
            if held is not None:
                if held.owner == me:
                    held.depth += 1
                    return True
                return False  # another thread of this process is the writer
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o600)
            if not _try_os_lock(fd):
                os.close(fd)
                return False
            _HELD[key] = _Held(fd, me, 1)
            return True

    def acquire(self) -> None:
        deadline = time.monotonic() + self.timeout_s
        while not self._try_acquire():
            if time.monotonic() >= deadline:
                raise LockTimeoutError(
                    "another writer holds the workspace lock",
                    details={"timeout_s": self.timeout_s},
                )
            time.sleep(self.poll_s)
        self._count += 1

    def release(self) -> None:
        if self._count == 0:
            return
        key = _key(self.path)
        with _STATE:
            held = _HELD.get(key)
            if held is None or held.owner != threading.get_ident():
                return
            self._count -= 1
            held.depth -= 1
            if held.depth > 0:
                return
            del _HELD[key]
            try:
                _os_unlock(held.fd)
            finally:
                os.close(held.fd)

    @property
    def held(self) -> bool:
        return self._count > 0

    def __enter__(self) -> WriterLock:
        self.acquire()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.release()


def writer_lock_is_free(path: Path) -> bool:
    """Non-blocking probe (used by status commands to label interrupted runs)."""
    lock = WriterLock(path, timeout_s=0.0)
    try:
        lock.acquire()
    except LockTimeoutError:
        return False
    lock.release()
    return True
