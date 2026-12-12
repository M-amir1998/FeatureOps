"""DuckDB connection factory with explicit resource limits.

Connections are in-memory (no persistent ``.duckdb`` file, so no multi-process
write contention) and read Parquet files listed in manifests explicitly.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import duckdb

from featureops.config import DuckDBSettings


def connect(settings: DuckDBSettings, temp_dir: Path) -> duckdb.DuckDBPyConnection:
    temp_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(
        ":memory:",
        config={
            "memory_limit": settings.memory_limit,
            "threads": str(settings.threads),
            "temp_directory": str(temp_dir),
            "preserve_insertion_order": "false",
        },
    )
    con.execute("SET TimeZone='UTC'")
    return con


@contextmanager
def duck(settings: DuckDBSettings, temp_dir: Path) -> Iterator[duckdb.DuckDBPyConnection]:
    con = connect(settings, temp_dir)
    try:
        yield con
    finally:
        con.close()


def quote_ident(name: str) -> str:
    """Quote an identifier that has already been validated by ``validate_identifier``."""
    return '"' + name.replace('"', '""') + '"'
