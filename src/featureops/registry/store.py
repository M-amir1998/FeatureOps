"""Authoritative local metadata registry (SQLite).

Design
------
* ``objects``: immutable manifests keyed by (kind, id). Re-putting identical
  content is a no-op; different content under the same id is a conflict.
* ``pointers``: small mutable references (source heads, active deployment,
  online publication records) updated with compare-and-set inside a
  transaction. This is the single commit point for publication.
* ``object_status``: lifecycle state of mutable-status objects (bundles).
* ``audit_events``: append-only log of state changes.
* ``pipeline_runs`` / ``task_runs``: durable pipeline execution state.

Concurrency: WAL mode, many readers, one writer at a time (writers also hold
the workspace ``WriterLock``). Every connection is opened per operation and
closed explicitly.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from featureops.errors import ConflictError, NotFoundError, StoreUnavailableError
from featureops.hashing import canonical_json, content_digest
from featureops.timeutil import Clock, SystemClock, iso

SCHEMA_VERSION = 1
_DDL = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS objects (
  kind TEXT NOT NULL, id TEXT NOT NULL, name TEXT, digest TEXT NOT NULL,
  manifest TEXT NOT NULL, created_at TEXT NOT NULL,
  PRIMARY KEY (kind, id)
);
CREATE INDEX IF NOT EXISTS objects_kind_name ON objects(kind, name);
CREATE TABLE IF NOT EXISTS pointers (
  name TEXT PRIMARY KEY, value TEXT NOT NULL, seq INTEGER NOT NULL,
  updated_at TEXT NOT NULL, detail TEXT
);
CREATE TABLE IF NOT EXISTS object_status (
  kind TEXT NOT NULL, id TEXT NOT NULL, status TEXT NOT NULL, updated_at TEXT NOT NULL,
  PRIMARY KEY (kind, id)
);
CREATE TABLE IF NOT EXISTS audit_events (
  seq INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT NOT NULL, object_id TEXT,
  detail TEXT NOT NULL, actor TEXT, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS pipeline_runs (
  run_id TEXT PRIMARY KEY, pipeline TEXT NOT NULL, config_digest TEXT NOT NULL,
  status TEXT NOT NULL, detail TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS task_runs (
  run_id TEXT NOT NULL, task TEXT NOT NULL, task_key TEXT NOT NULL, status TEXT NOT NULL,
  attempts INTEGER NOT NULL, output TEXT, error TEXT, started_at TEXT, finished_at TEXT,
  PRIMARY KEY (run_id, task)
);
CREATE INDEX IF NOT EXISTS task_runs_key ON task_runs(task_key, status);
"""


@dataclass(frozen=True)
class StoredObject:
    kind: str
    id: str
    name: str | None
    digest: str
    manifest: dict[str, Any]
    created_at: str


@dataclass(frozen=True)
class Pointer:
    name: str
    value: str
    seq: int
    updated_at: str
    detail: dict[str, Any]


class Tx:
    """Operations inside one ``BEGIN IMMEDIATE`` transaction."""

    def __init__(self, conn: sqlite3.Connection, clock: Clock) -> None:
        self.conn = conn
        self.clock = clock

    def now(self) -> str:
        return iso(self.clock.now())

    def put_object(
        self,
        kind: str,
        obj_id: str,
        manifest: dict[str, Any],
        *,
        name: str | None = None,
        identity: dict[str, Any] | None = None,
    ) -> bool:
        """Insert immutable object. Returns True if inserted, False if identical exists.

        ``identity`` is the content that defines the id (defaults to the
        manifest). Run metadata outside ``identity`` may differ on re-put.
        """
        digest = content_digest(identity if identity is not None else manifest)
        row = self.conn.execute(
            "SELECT digest FROM objects WHERE kind=? AND id=?", (kind, obj_id)
        ).fetchone()
        if row is not None:
            if row[0] != digest:
                raise ConflictError(
                    f"{kind} {obj_id} already exists with different content",
                    details={"kind": kind, "id": obj_id},
                )
            return False
        self.conn.execute(
            "INSERT INTO objects(kind, id, name, digest, manifest, created_at) "
            "VALUES (?,?,?,?,?,?)",
            (kind, obj_id, name, digest, canonical_json(manifest), self.now()),
        )
        return True

    def get_pointer(self, name: str) -> Pointer | None:
        row = self.conn.execute(
            "SELECT name, value, seq, updated_at, detail FROM pointers WHERE name=?", (name,)
        ).fetchone()
        if row is None:
            return None
        return Pointer(row[0], row[1], row[2], row[3], json.loads(row[4] or "{}"))

    def set_pointer(
        self,
        name: str,
        value: str,
        *,
        expected: str | object | None = ...,
        detail: dict[str, Any] | None = None,
    ) -> Pointer:
        """Compare-and-set a pointer. ``expected=...`` skips the check."""
        cur = self.get_pointer(name)
        if expected is not ...:
            cur_value = cur.value if cur else None
            if cur_value != expected:
                raise ConflictError(
                    f"pointer {name} changed concurrently",
                    details={"expected": expected, "actual": cur_value},
                )
        seq = (cur.seq + 1) if cur else 1
        payload = canonical_json(detail or {})
        self.conn.execute(
            "INSERT INTO pointers(name, value, seq, updated_at, detail) VALUES (?,?,?,?,?) "
            "ON CONFLICT(name) DO UPDATE SET value=excluded.value, seq=excluded.seq, "
            "updated_at=excluded.updated_at, detail=excluded.detail",
            (name, value, seq, self.now(), payload),
        )
        return Pointer(name, value, seq, self.now(), detail or {})

    def set_status(self, kind: str, obj_id: str, status: str) -> None:
        self.conn.execute(
            "INSERT INTO object_status(kind, id, status, updated_at) VALUES (?,?,?,?) "
            "ON CONFLICT(kind, id) DO UPDATE SET status=excluded.status, "
            "updated_at=excluded.updated_at",
            (kind, obj_id, status, self.now()),
        )

    def get_status(self, kind: str, obj_id: str) -> str | None:
        row = self.conn.execute(
            "SELECT status FROM object_status WHERE kind=? AND id=?", (kind, obj_id)
        ).fetchone()
        return None if row is None else str(row[0])

    def audit(
        self, kind: str, object_id: str | None, detail: dict[str, Any], actor: str | None = None
    ) -> None:
        self.conn.execute(
            "INSERT INTO audit_events(kind, object_id, detail, actor, created_at) "
            "VALUES (?,?,?,?,?)",
            (kind, object_id, canonical_json(detail), actor, self.now()),
        )


class Registry:
    def __init__(self, path: Path, clock: Clock | None = None, timeout_s: float = 10.0) -> None:
        self.path = path
        self.clock: Clock = clock or SystemClock()
        self.timeout_s = timeout_s
        self._init()

    def _connect(self) -> sqlite3.Connection:
        try:
            conn = sqlite3.connect(self.path, timeout=self.timeout_s, isolation_level=None)
        except sqlite3.Error as exc:
            raise StoreUnavailableError(f"cannot open registry: {exc}") from exc
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=FULL")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute(f"PRAGMA busy_timeout={int(self.timeout_s * 1000)}")
        return conn

    def _init(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = self._connect()
        try:
            conn.executescript(_DDL)
            conn.execute(
                "INSERT OR IGNORE INTO meta(key, value) VALUES ('schema_version', ?)",
                (str(SCHEMA_VERSION),),
            )
        finally:
            conn.close()

    @contextmanager
    def tx(self) -> Iterator[Tx]:
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield Tx(conn, self.clock)
            except BaseException:
                conn.execute("ROLLBACK")
                raise
            conn.execute("COMMIT")
        finally:
            conn.close()

    @contextmanager
    def read(self) -> Iterator[sqlite3.Connection]:
        conn = self._connect()
        try:
            yield conn
        finally:
            conn.close()

    # ---- read helpers -------------------------------------------------
    def get_object(self, kind: str, obj_id: str) -> StoredObject:
        obj = self.find_object(kind, obj_id)
        if obj is None:
            raise NotFoundError(f"{kind} {obj_id} not found", details={"kind": kind, "id": obj_id})
        return obj

    def find_object(self, kind: str, obj_id: str) -> StoredObject | None:
        with self.read() as conn:
            row = conn.execute(
                "SELECT kind, id, name, digest, manifest, created_at FROM objects "
                "WHERE kind=? AND id=?",
                (kind, obj_id),
            ).fetchone()
        if row is None:
            return None
        return StoredObject(row[0], row[1], row[2], row[3], json.loads(row[4]), row[5])

    def list_objects(self, kind: str, name: str | None = None) -> list[StoredObject]:
        sql = "SELECT kind, id, name, digest, manifest, created_at FROM objects WHERE kind=?"
        args: tuple[Any, ...] = (kind,)
        if name is not None:
            sql += " AND name=?"
            args = (kind, name)
        sql += " ORDER BY created_at, id"
        with self.read() as conn:
            rows = conn.execute(sql, args).fetchall()
        return [StoredObject(r[0], r[1], r[2], r[3], json.loads(r[4]), r[5]) for r in rows]

    def get_pointer(self, name: str) -> Pointer | None:
        with self.read() as conn:
            row = conn.execute(
                "SELECT name, value, seq, updated_at, detail FROM pointers WHERE name=?", (name,)
            ).fetchone()
        if row is None:
            return None
        return Pointer(row[0], row[1], row[2], row[3], json.loads(row[4] or "{}"))

    def list_pointers(self, prefix: str) -> list[Pointer]:
        with self.read() as conn:
            rows = conn.execute(
                "SELECT name, value, seq, updated_at, detail FROM pointers "
                "WHERE substr(name, 1, ?) = ? ORDER BY name",
                (len(prefix), prefix),
            ).fetchall()
        return [Pointer(r[0], r[1], r[2], r[3], json.loads(r[4] or "{}")) for r in rows]

    def get_status(self, kind: str, obj_id: str) -> str | None:
        with self.read() as conn:
            row = conn.execute(
                "SELECT status FROM object_status WHERE kind=? AND id=?", (kind, obj_id)
            ).fetchone()
        return None if row is None else str(row[0])

    def audit_events(
        self, *, since: str | None = None, until: str | None = None, limit: int = 10_000
    ) -> tuple[list[dict[str, Any]], bool]:
        """Audit events in insertion order within ``[since, until]``.

        Returns ``(events, truncated)``; ``truncated`` is true if more than
        ``limit`` events matched, in which case the newest ``limit`` are
        returned (still in insertion order).
        """
        sql = "SELECT seq, kind, object_id, detail, actor, created_at FROM audit_events WHERE 1=1"
        args: list[Any] = []
        if since:
            sql += " AND created_at >= ?"
            args.append(since)
        if until:
            sql += " AND created_at <= ?"
            args.append(until)
        sql += " ORDER BY seq DESC LIMIT ?"
        args.append(int(limit) + 1)
        with self.read() as conn:
            rows = conn.execute(sql, tuple(args)).fetchall()
        truncated = len(rows) > limit
        rows = rows[:limit][::-1]
        events = [
            {
                "seq": r[0],
                "kind": r[1],
                "object_id": r[2],
                "detail": json.loads(r[3]),
                "actor": r[4],
                "created_at": r[5],
            }
            for r in rows
        ]
        return events, truncated

    def task_runs(self) -> list[dict[str, Any]]:
        """Last recorded state of every pipeline task (one row per run and task)."""
        cols = ("run_id", "task", "status", "attempts", "error", "started_at", "finished_at")
        with self.read() as conn:
            rows = conn.execute(
                f"SELECT {', '.join(cols)} FROM task_runs ORDER BY run_id, task"
            ).fetchall()
        return [dict(zip(cols, r, strict=True)) for r in rows]

    def audit_log(self, limit: int = 100, kind: str | None = None) -> list[dict[str, Any]]:
        sql = "SELECT seq, kind, object_id, detail, actor, created_at FROM audit_events"
        args: tuple[Any, ...] = ()
        if kind:
            sql += " WHERE kind=?"
            args = (kind,)
        sql += " ORDER BY seq DESC LIMIT ?"
        args = (*args, int(limit))
        with self.read() as conn:
            rows = conn.execute(sql, args).fetchall()
        return [
            {
                "seq": r[0],
                "kind": r[1],
                "object_id": r[2],
                "detail": json.loads(r[3]),
                "actor": r[4],
                "created_at": r[5],
            }
            for r in rows
        ]
