"""Test-only failure injection.

Disabled unless the environment variable ``FEATUREOPS_FAILPOINTS`` is set,
e.g. ``FEATUREOPS_FAILPOINTS=snapshot.before_commit:exit``. Modes:

* ``raise`` -> raise :class:`SimulatedCrash` (in-process tests)
* ``exit``  -> ``os._exit(70)`` (subprocess "process killed" tests)

There is no API or CLI surface to enable failpoints at runtime.
"""

from __future__ import annotations

import os

ENV = "FEATUREOPS_FAILPOINTS"


class SimulatedCrash(RuntimeError):
    pass


def _active() -> dict[str, str]:
    raw = os.environ.get(ENV, "")
    out: dict[str, str] = {}
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        name, _, mode = item.partition(":")
        out[name] = mode or "raise"
    return out


def maybe_fail(name: str) -> None:
    active = _active()
    if name not in active:
        return
    if active[name] == "exit":
        os._exit(70)
    raise SimulatedCrash(f"failpoint {name}")
