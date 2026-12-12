"""Benchmark environment capture: what the numbers were measured on.

Records only non-identifying facts (OS release, CPU model string, logical
CPU count, RAM, clock and load at start, package versions, commit). No
hostname, user name or paths.
"""

from __future__ import annotations

import ctypes
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any


def peak_rss_bytes() -> int | None:
    """Peak resident memory of *this* process, or None if not measurable here."""
    if sys.platform == "win32":
        from ctypes import wintypes

        class _Counters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        try:
            k32 = ctypes.WinDLL("kernel32")
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            fn = k32.K32GetProcessMemoryInfo
            fn.argtypes = [wintypes.HANDLE, ctypes.POINTER(_Counters), wintypes.DWORD]
            fn.restype = wintypes.BOOL
            counters = _Counters()
            counters.cb = ctypes.sizeof(_Counters)
            if not fn(k32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
                return None
            return int(counters.PeakWorkingSetSize)
        except (OSError, AttributeError):
            return None
    try:
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(peak if sys.platform == "darwin" else peak * 1024)
    except (ImportError, OSError):
        return None


def total_ram_bytes() -> int | None:
    if sys.platform == "win32":

        class _MemStatus(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = _MemStatus()
        status.dwLength = ctypes.sizeof(_MemStatus)
        windll = getattr(ctypes, "windll", None)
        if windll is None or not windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return None
        return int(status.ullTotalPhys)
    try:
        return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
    except (ValueError, OSError, AttributeError):
        return None


def cpu_state() -> dict[str, Any]:
    """Effective CPU clock and background load when measurement starts (Windows).

    ``Win32_Processor.CurrentClockSpeed`` usually reports the base clock, so the
    effective clock is derived from the ``% Processor Performance`` counter
    (base clock x performance / 100). Counter names are localized; on failure
    the values are reported as unavailable.
    """
    unavailable: dict[str, Any] = {
        "base_clock_mhz": None,
        "effective_clock_mhz": None,
        "load_percent": None,
        "source": "unavailable",
    }
    if sys.platform != "win32":
        return unavailable
    script = (
        "$p = Get-CimInstance Win32_Processor | Select-Object -First 1; "
        "$c = (Get-Counter '\\Processor Information(_Total)\\% Processor Performance' "
        "-SampleInterval 1 -MaxSamples 2).CounterSamples | Select-Object -Last 1; "
        '"$($p.MaxClockSpeed) $([math]::Round($c.CookedValue)) $($p.LoadPercentage)"'
    )
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command", script],
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        ).stdout.split()
    except (OSError, subprocess.SubprocessError):
        return unavailable
    base, perf, load = (int(x) if x.isdigit() else None for x in [*out, "", "", ""][:3])
    return {
        "base_clock_mhz": base,
        "effective_clock_mhz": round(base * perf / 100) if base and perf else None,
        "load_percent": load,
        "source": "Win32_Processor + % Processor Performance counter",
    }


def git_state(repo: Path) -> dict[str, Any]:
    def run(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=repo, capture_output=True, text=True, timeout=30, check=True
        ).stdout.strip()

    try:
        return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain"))}
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "dirty": None}


def environment(repo: Path) -> dict[str, Any]:
    from featureops import __version__
    from featureops.training.model import package_versions

    ram = total_ram_bytes()
    return {
        "featureops": __version__,
        "os": platform.platform(terse=True),
        "machine": platform.machine(),
        "cpu": platform.processor() or None,
        "logical_cpus": os.cpu_count(),
        "ram_gib": round(ram / 2**30, 1) if ram else None,
        "cpu_at_start": cpu_state(),
        "packages": package_versions(),
        "git": git_state(repo),
        "timer": "time.perf_counter (monotonic)",
    }
