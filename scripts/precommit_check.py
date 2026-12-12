"""Pre-commit safety checks on *staged* files (run before every commit).

``--all`` scans every tracked file instead (the CI ``scan`` stage).

Checks: forbidden file types, size limits, private host paths, the local OS
username/home directory, and common credential patterns. No private literals
are stored in this file; host-specific values are discovered at runtime.
"""

from __future__ import annotations

import getpass
import re
import subprocess
import sys
from pathlib import Path

MAX_BYTES = 1_000_000
MAX_ASSET_BYTES = 3_200_000
ASSET_DIRS = ("docs/assets/",)
FORBIDDEN_SUFFIXES = {
    ".parquet",
    ".db",
    ".sqlite",
    ".sqlite3",
    ".duckdb",
    ".joblib",
    ".pkl",
    ".pickle",
    ".env",
    ".pem",
    ".key",
}
# Account names of CI/service users: too generic to treat as private (a
# Jenkins agent usually runs as ``jenkins``, which every doc mentions).
SERVICE_ACCOUNTS = {"jenkins", "runner", "root", "build", "docker", "ubuntu", "admin", "user"}
GENERIC_PATTERNS = [
    re.compile(r"[A-Za-z]:\\\\?Users\\\\?[A-Za-z0-9._-]+"),
    re.compile(r"/home/[a-z_][a-z0-9_-]+/"),
    re.compile(r"/Users/[A-Za-z0-9._-]+/"),
    re.compile("-----BEGIN " + r"[A-Z ]*PRIVATE KEY-----"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bsk-[A-Za-z0-9]{32,}\b"),
]


def staged_files() -> list[str]:
    return _git_lines("diff", "--cached", "--name-only", "--diff-filter=ACMR")


def tracked_files() -> list[str]:
    return _git_lines("ls-files")


def _git_lines(*args: str) -> list[str]:
    out = subprocess.run(["git", *args], capture_output=True, text=True, check=True)
    return [line for line in out.stdout.splitlines() if line.strip()]


def host_patterns() -> list[re.Pattern[str]]:
    """Patterns for this machine's home directory and account name."""
    user = getpass.getuser()
    home = str(Path.home())
    dynamic = [re.compile(re.escape(home), re.IGNORECASE)]
    if len(user) >= 4 and user.lower() not in SERVICE_ACCOUNTS:
        dynamic.append(re.compile(r"\b" + re.escape(user) + r"\b", re.IGNORECASE))
    return dynamic


def first_private_match(text: str, extra: list[re.Pattern[str]] | None = None) -> int | None:
    """1-based line of the first private-path/secret match in ``text``, else None."""
    for pat in GENERIC_PATTERNS + (extra or []):
        m = pat.search(text)
        if m:
            return text.count("\n", 0, m.start()) + 1
    return None


def main(argv: list[str] | None = None) -> int:
    scan_all = "--all" in (sys.argv[1:] if argv is None else argv)
    files = tracked_files() if scan_all else staged_files()
    dynamic = host_patterns()
    problems: list[str] = []
    for name in files:
        path = Path(name)
        if path.suffix.lower() in FORBIDDEN_SUFFIXES or path.name.startswith(".env"):
            problems.append(f"{name}: forbidden file type")
            continue
        if not path.is_file():
            continue
        size = path.stat().st_size
        limit = MAX_ASSET_BYTES if name.startswith(ASSET_DIRS) else MAX_BYTES
        if size > limit:
            problems.append(f"{name}: {size} bytes exceeds {limit}")
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        if name == "scripts/precommit_check.py":
            continue
        line = first_private_match(text, dynamic)
        if line is not None:
            problems.append(f"{name}:{line}: matches private/secret pattern")
    if problems:
        print("precommit_check: FAILED")
        for p in problems:
            print("  -", p)
        return 1
    print(f"precommit_check: OK ({len(files)} {'tracked' if scan_all else 'staged'} files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
