"""Local CI: runs the same required stages as the Jenkinsfile, without Jenkins.

Usage: uv run python scripts/ci.py [--quick] [--with-e2e]
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time

STAGES: list[tuple[str, list[str]]] = [
    ("lock-check", ["uv", "lock", "--check"]),
    ("ruff-format", ["uv", "run", "ruff", "format", "--check", "src", "tests", "scripts"]),
    ("ruff-check", ["uv", "run", "ruff", "check", "src", "tests", "scripts"]),
    ("mypy", ["uv", "run", "mypy"]),
    ("pytest-core", ["uv", "run", "pytest", "-q", "-m", "not service and not e2e"]),
]
E2E = ("pytest-e2e", ["uv", "run", "pytest", "-q", "-m", "e2e"])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="skip mypy")
    parser.add_argument("--with-e2e", action="store_true")
    args = parser.parse_args()
    stages = [s for s in STAGES if not (args.quick and s[0] == "mypy")]
    if args.with_e2e:
        stages.append(E2E)
    results = []
    for name, cmd in stages:
        start = time.monotonic()
        proc = subprocess.run(cmd, check=False)
        dur = time.monotonic() - start
        results.append((name, proc.returncode, dur))
        print(f"== {name}: {'PASS' if proc.returncode == 0 else 'FAIL'} ({dur:.1f}s)")
        if proc.returncode != 0:
            break
    failed = [r for r in results if r[1] != 0]
    print("\nSummary:")
    for name, rc, dur in results:
        print(f"  {name:14} {'PASS' if rc == 0 else 'FAIL'} {dur:6.1f}s")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
