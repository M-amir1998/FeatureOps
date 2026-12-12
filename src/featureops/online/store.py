"""Online store contract and the local SQLite adapter.

Contract
--------
* A *generation* is an immutable set of feature rows for one feature set
  version, computed at one ``as_of`` from pinned snapshots.
* Rows are written to a ``staging`` generation; ``publish`` atomically marks
  it ``published`` and moves the feature set's ``current`` pointer
  (compare-and-set) in one transaction. Readers never see staging rows.
* A read resolves the generation once and reads all requested keys inside
  one read transaction (WAL snapshot isolation), so a request never mixes
  generations and is not affected by concurrent publish or retention.
* Never falls back to another feature set version: an absent version is an
  error, an absent entity is reported as ``missing_entity``.

The online store is derived serving state, rebuildable from offline
snapshots; the registry holds generation lineage.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from featureops.errors import (
    ConflictError,
    IncompatibleError,
    IntegrityError,
    InvalidInputError,
    NotFoundError,
    StoreUnavailableError,
)
from featureops.timeutil import Clock, SystemClock, iso, parse_utc

_DDL = """
CREATE TABLE IF NOT EXISTS generations (
  generation_id TEXT PRIMARY KEY, feature_set_version TEXT NOT NULL, fingerprint TEXT NOT NULL,
  as_of TEXT NOT NULL, status TEXT NOT NULL, row_count INTEGER, checksum TEXT,
  manifest TEXT NOT NULL, created_at TEXT NOT NULL, published_at TEXT
);
CREATE INDEX IF NOT EXISTS generations_fsv ON generations(feature_set_version, status);
CREATE TABLE IF NOT EXISTS feature_rows (
  generation_id TEXT NOT NULL, entity_key TEXT NOT NULL, payload TEXT NOT NULL,
  PRIMARY KEY (generation_id, entity_key)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS current_generation (
  feature_set_version TEXT PRIMARY KEY, generation_id TEXT NOT NULL,
  previous_generation_id TEXT, seq INTEGER NOT NULL, updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS switch_log (
  seq INTEGER PRIMARY KEY AUTOINCREMENT, feature_set_version TEXT NOT NULL,
  from_generation TEXT, to_generation TEXT NOT NULL, action TEXT NOT NULL,
  reason TEXT, at TEXT NOT NULL
);
"""
_READ_CHUNK = 500


@dataclass(frozen=True)
class GenerationInfo:
    generation_id: str
    feature_set_version: str
    fingerprint: str
    as_of: str
    status: str
    row_count: int | None
    checksum: str | None
    manifest: dict[str, Any]
    created_at: str
    published_at: str | None

    @property
    def feature_names(self) -> list[str]:
        return list(self.manifest["feature_names"])

    @property
    def dtypes(self) -> list[str]:
        return list(self.manifest["dtypes"])


@dataclass(frozen=True)
class OnlineRecord:
    entity_key: str
    status: str  # ok | missing_entity
    values: dict[str, Any] | None
    latest_event_time: str | None


@dataclass
class OnlineReadResult:
    generation: GenerationInfo
    records: list[OnlineRecord] = field(default_factory=list)

    @property
    def missing(self) -> list[str]:
        return [r.entity_key for r in self.records if r.status == "missing_entity"]


def _coerce(value: Any, dtype: str) -> Any:
    if value is None:
        return None
    if dtype == "int64":
        return int(value)
    if dtype == "float64":
        return float(value)
    if dtype == "bool":
        return bool(value)
    return str(value)


def encode_payload(values: Sequence[Any], latest_event_time: str | None) -> str:
    return json.dumps(
        {"v": list(values), "t": latest_event_time}, separators=(",", ":"), allow_nan=False
    )


def rows_checksum(rows: Sequence[tuple[str, str]]) -> str:
    h = hashlib.sha256()
    for key, payload in sorted(rows):
        h.update(key.encode("utf-8"))
        h.update(b"\x00")
        h.update(payload.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def generation_age_seconds(gen: GenerationInfo, now: Any) -> float:
    return float((now - parse_utc(gen.as_of)).total_seconds())


class SQLiteOnlineStore:
    def __init__(self, path: Path, clock: Clock | None = None, timeout_s: float = 10.0) -> None:
        self.path = path
        self.clock: Clock = clock or SystemClock()
        self.timeout_s = timeout_s
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = self._connect()
        try:
            conn.executescript(_DDL)
        finally:
            conn.close()

    def _connect(self) -> sqlite3.Connection:
        if not self.path.parent.exists():
            raise StoreUnavailableError("online store directory missing")
        try:
            conn = sqlite3.connect(self.path, timeout=self.timeout_s, isolation_level=None)
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=FULL")
            conn.execute(f"PRAGMA busy_timeout={int(self.timeout_s * 1000)}")
        except sqlite3.Error as exc:
            raise StoreUnavailableError(f"online store unavailable: {exc}") from exc
        return conn

    @contextmanager
    def _tx(self, mode: str = "IMMEDIATE") -> Iterator[sqlite3.Connection]:
        conn = self._connect()
        try:
            conn.execute(f"BEGIN {mode}")
            try:
                yield conn
            except BaseException:
                conn.execute("ROLLBACK")
                raise
            conn.execute("COMMIT")
        except sqlite3.Error as exc:
            raise StoreUnavailableError(f"online store error: {exc}") from exc
        finally:
            conn.close()

    @staticmethod
    def _gen_from_row(row: Sequence[Any]) -> GenerationInfo:
        return GenerationInfo(
            generation_id=row[0],
            feature_set_version=row[1],
            fingerprint=row[2],
            as_of=row[3],
            status=row[4],
            row_count=row[5],
            checksum=row[6],
            manifest=json.loads(row[7]),
            created_at=row[8],
            published_at=row[9],
        )

    _GEN_COLS = (
        "generation_id, feature_set_version, fingerprint, as_of, status, row_count, "
        "checksum, manifest, created_at, published_at"
    )

    # ---- generation lifecycle ------------------------------------------------
    def find_generation(self, generation_id: str) -> GenerationInfo | None:
        with self._tx("DEFERRED") as conn:
            row = conn.execute(
                f"SELECT {self._GEN_COLS} FROM generations WHERE generation_id=?",
                (generation_id,),
            ).fetchone()
        return None if row is None else self._gen_from_row(row)

    def get_generation(self, generation_id: str) -> GenerationInfo:
        gen = self.find_generation(generation_id)
        if gen is None:
            raise NotFoundError(f"generation {generation_id} not found")
        return gen

    def begin_generation(
        self,
        generation_id: str,
        feature_set_version: str,
        fingerprint: str,
        as_of: str,
        manifest: dict[str, Any],
    ) -> None:
        """Create (or reset an interrupted) staging generation."""
        with self._tx() as conn:
            row = conn.execute(
                "SELECT status FROM generations WHERE generation_id=?", (generation_id,)
            ).fetchone()
            if row is not None:
                if row[0] in ("published", "retired"):
                    raise ConflictError(f"generation {generation_id} already {row[0]}")
                conn.execute("DELETE FROM feature_rows WHERE generation_id=?", (generation_id,))
                conn.execute("DELETE FROM generations WHERE generation_id=?", (generation_id,))
            conn.execute(
                "INSERT INTO generations(generation_id, feature_set_version, fingerprint, as_of, "
                "status, row_count, checksum, manifest, created_at, published_at) "
                "VALUES (?,?,?,?, 'staging', NULL, NULL, ?, ?, NULL)",
                (
                    generation_id,
                    feature_set_version,
                    fingerprint,
                    as_of,
                    json.dumps(manifest, sort_keys=True),
                    iso(self.clock.now()),
                ),
            )

    def write_batch(self, generation_id: str, rows: Sequence[tuple[str, str]]) -> None:
        with self._tx() as conn:
            status = conn.execute(
                "SELECT status FROM generations WHERE generation_id=?", (generation_id,)
            ).fetchone()
            if status is None or status[0] != "staging":
                raise ConflictError(f"generation {generation_id} is not staging")
            try:
                conn.executemany(
                    "INSERT INTO feature_rows(generation_id, entity_key, payload) VALUES (?,?,?)",
                    [(generation_id, k, p) for k, p in rows],
                )
            except sqlite3.IntegrityError as exc:
                raise IntegrityError(f"duplicate entity key in generation: {exc}") from exc

    def verify_generation(self, generation_id: str) -> tuple[int, str]:
        with self._tx("DEFERRED") as conn:
            rows = conn.execute(
                "SELECT entity_key, payload FROM feature_rows WHERE generation_id=?",
                (generation_id,),
            ).fetchall()
        return len(rows), rows_checksum([(r[0], r[1]) for r in rows])

    def publish(
        self,
        generation_id: str,
        *,
        expected_rows: int,
        expected_checksum: str,
        expected_current: str | object | None = ...,
        allow_backwards: bool = False,
        reason: str = "materialize",
    ) -> None:
        """Verify a staging generation and atomically make it current."""
        with self._tx() as conn:
            row = conn.execute(
                f"SELECT {self._GEN_COLS} FROM generations WHERE generation_id=?",
                (generation_id,),
            ).fetchone()
            if row is None:
                raise NotFoundError(f"generation {generation_id} not found")
            gen = self._gen_from_row(row)
            if gen.status != "staging":
                raise ConflictError(f"generation {generation_id} is {gen.status}, not staging")
            stored = conn.execute(
                "SELECT entity_key, payload FROM feature_rows WHERE generation_id=?",
                (generation_id,),
            ).fetchall()
            checksum = rows_checksum([(r[0], r[1]) for r in stored])
            if len(stored) != expected_rows or checksum != expected_checksum:
                raise IntegrityError(
                    "generation verification failed",
                    details={"rows": len(stored), "expected_rows": expected_rows},
                )
            cur = conn.execute(
                "SELECT generation_id, seq FROM current_generation WHERE feature_set_version=?",
                (gen.feature_set_version,),
            ).fetchone()
            cur_id = cur[0] if cur else None
            if expected_current is not ... and cur_id != expected_current:
                raise ConflictError(
                    "current generation changed concurrently",
                    details={"expected": expected_current, "actual": cur_id},
                )
            if cur_id is not None and not allow_backwards:
                cur_asof = conn.execute(
                    "SELECT as_of FROM generations WHERE generation_id=?", (cur_id,)
                ).fetchone()[0]
                if gen.as_of < cur_asof:
                    raise ConflictError(
                        "refusing to move the online pointer backwards in time "
                        "(use rollback for an explicit switch)",
                        details={"current_as_of": cur_asof, "new_as_of": gen.as_of},
                    )
            now = iso(self.clock.now())
            conn.execute(
                "UPDATE generations SET status='published', row_count=?, checksum=?, "
                "published_at=? WHERE generation_id=?",
                (len(stored), checksum, now, generation_id),
            )
            self._switch(conn, gen.feature_set_version, cur, generation_id, reason, now)

    def _switch(
        self,
        conn: sqlite3.Connection,
        fsv: str,
        cur: Sequence[Any] | None,
        to_id: str,
        action: str,
        now: str,
    ) -> None:
        seq = (cur[1] + 1) if cur else 1
        conn.execute(
            "INSERT INTO current_generation(feature_set_version, generation_id, "
            "previous_generation_id, seq, updated_at) VALUES (?,?,?,?,?) "
            "ON CONFLICT(feature_set_version) DO UPDATE SET generation_id=excluded.generation_id, "
            "previous_generation_id=excluded.previous_generation_id, seq=excluded.seq, "
            "updated_at=excluded.updated_at",
            (fsv, to_id, cur[0] if cur else None, seq, now),
        )
        conn.execute(
            "INSERT INTO switch_log(feature_set_version, from_generation, to_generation, action, "
            "reason, at) VALUES (?,?,?,?,?,?)",
            (fsv, cur[0] if cur else None, to_id, action, action, now),
        )

    def rollback(self, feature_set_version: str, to_generation_id: str, reason: str = "") -> None:
        """Explicitly switch the pointer to a retained published generation."""
        with self._tx() as conn:
            row = conn.execute(
                f"SELECT {self._GEN_COLS} FROM generations WHERE generation_id=?",
                (to_generation_id,),
            ).fetchone()
            if row is None:
                raise NotFoundError(f"generation {to_generation_id} not found")
            gen = self._gen_from_row(row)
            if gen.feature_set_version != feature_set_version:
                raise IncompatibleError("generation belongs to a different feature set version")
            if gen.status != "published":
                raise ConflictError(
                    f"generation {to_generation_id} is {gen.status}; rebuild it before rollback"
                )
            count = conn.execute(
                "SELECT count(*) FROM feature_rows WHERE generation_id=?", (to_generation_id,)
            ).fetchone()[0]
            if count != gen.row_count:
                raise IntegrityError("retained generation is incomplete; refusing rollback")
            cur = conn.execute(
                "SELECT generation_id, seq FROM current_generation WHERE feature_set_version=?",
                (feature_set_version,),
            ).fetchone()
            self._switch(
                conn,
                feature_set_version,
                cur,
                to_generation_id,
                f"rollback:{reason}" if reason else "rollback",
                iso(self.clock.now()),
            )

    def current(self, feature_set_version: str) -> GenerationInfo | None:
        with self._tx("DEFERRED") as conn:
            return self._current(conn, feature_set_version)

    def _current(self, conn: sqlite3.Connection, fsv: str) -> GenerationInfo | None:
        row = conn.execute(
            f"SELECT {', '.join('g.' + c.strip() for c in self._GEN_COLS.split(','))} "
            "FROM current_generation c JOIN generations g ON g.generation_id = c.generation_id "
            "WHERE c.feature_set_version=?",
            (fsv,),
        ).fetchone()
        return None if row is None else self._gen_from_row(row)

    def list_generations(self, feature_set_version: str | None = None) -> list[GenerationInfo]:
        sql = f"SELECT {self._GEN_COLS} FROM generations"
        args: tuple[Any, ...] = ()
        if feature_set_version:
            sql += " WHERE feature_set_version=?"
            args = (feature_set_version,)
        sql += " ORDER BY as_of, created_at"
        with self._tx("DEFERRED") as conn:
            return [self._gen_from_row(r) for r in conn.execute(sql, args).fetchall()]

    def switch_log(self, feature_set_version: str) -> list[dict[str, Any]]:
        with self._tx("DEFERRED") as conn:
            rows = conn.execute(
                "SELECT seq, from_generation, to_generation, action, at FROM switch_log "
                "WHERE feature_set_version=? ORDER BY seq",
                (feature_set_version,),
            ).fetchall()
        return [dict(zip(("seq", "from", "to", "action", "at"), r, strict=True)) for r in rows]

    def switch_events(self) -> list[dict[str, Any]]:
        """Every pointer switch for every feature set version, in commit order."""
        with self._tx("DEFERRED") as conn:
            rows = conn.execute(
                "SELECT seq, feature_set_version, from_generation, to_generation, action, at "
                "FROM switch_log ORDER BY seq"
            ).fetchall()
        cols = ("seq", "feature_set_version", "from", "to", "action", "at")
        return [dict(zip(cols, r, strict=True)) for r in rows]

    # ---- reads -------------------------------------------------------------
    def get_features(
        self,
        entity_keys: Sequence[str],
        feature_set_version: str,
        generation_id: str | None = None,
        *,
        max_keys: int = 1000,
    ) -> OnlineReadResult:
        if len(entity_keys) > max_keys:
            raise InvalidInputError(f"too many entity keys (max {max_keys})")
        with self._tx("DEFERRED") as conn:
            if generation_id is None:
                gen = self._current(conn, feature_set_version)
                if gen is None:
                    raise NotFoundError(f"no published generation for {feature_set_version}")
            else:
                row = conn.execute(
                    f"SELECT {self._GEN_COLS} FROM generations WHERE generation_id=?",
                    (generation_id,),
                ).fetchone()
                if row is None:
                    raise NotFoundError(f"generation {generation_id} not found")
                gen = self._gen_from_row(row)
                if gen.feature_set_version != feature_set_version:
                    raise IncompatibleError(
                        "generation belongs to a different feature set version",
                        details={
                            "requested": feature_set_version,
                            "generation": gen.feature_set_version,
                        },
                    )
                if gen.status != "published":
                    raise ConflictError(f"generation {generation_id} is {gen.status}")
            found: dict[str, str] = {}
            unique = list(dict.fromkeys(entity_keys))
            for i in range(0, len(unique), _READ_CHUNK):
                chunk = unique[i : i + _READ_CHUNK]
                marks = ",".join("?" * len(chunk))
                for key, payload in conn.execute(
                    f"SELECT entity_key, payload FROM feature_rows "
                    f"WHERE generation_id=? AND entity_key IN ({marks})",
                    (gen.generation_id, *chunk),
                ):
                    found[key] = payload
        names, dtypes = gen.feature_names, gen.dtypes
        records = []
        for key in entity_keys:
            payload = found.get(key)
            if payload is None:
                records.append(OnlineRecord(key, "missing_entity", None, None))
                continue
            data = json.loads(payload)
            values = {n: _coerce(v, d) for n, v, d in zip(names, data["v"], dtypes, strict=True)}
            records.append(OnlineRecord(key, "ok", values, data["t"]))
        return OnlineReadResult(gen, records)

    # ---- retention -----------------------------------------------------------
    def prune(
        self,
        feature_set_version: str,
        keep: int = 2,
        protected: Sequence[str] = (),
        *,
        dry_run: bool = True,
    ) -> list[str]:
        """Retire published generations beyond the newest ``keep`` (never current/protected).

        Also removes abandoned staging generations.
        """
        with self._tx() as conn:
            cur = conn.execute(
                "SELECT generation_id, previous_generation_id FROM current_generation "
                "WHERE feature_set_version=?",
                (feature_set_version,),
            ).fetchone()
            keep_ids = {x for x in (cur or ()) if x} | set(protected)
            gens = conn.execute(
                "SELECT generation_id, status FROM generations WHERE feature_set_version=? "
                "ORDER BY as_of DESC, created_at DESC",
                (feature_set_version,),
            ).fetchall()
            published = [g for g, s in gens if s == "published"]
            keep_ids |= set(published[:keep])
            victims = [g for g, s in gens if s in ("published", "staging") and g not in keep_ids]
            if not dry_run:
                for g in victims:
                    conn.execute("DELETE FROM feature_rows WHERE generation_id=?", (g,))
                    conn.execute(
                        "UPDATE generations SET status='retired' WHERE generation_id=?", (g,)
                    )
        return victims
