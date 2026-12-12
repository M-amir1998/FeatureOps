"""Small durable DAG runner (local, single writer).

Semantics
---------
* A pipeline *spec* is built from validated parameters; every task declares
  its logical ``inputs``. A task key is the digest of (pipeline, version,
  task, inputs, upstream task keys) - a Merkle chain, so a changed upstream
  input changes every downstream key.
* The run id is the digest of (pipeline, version, parameters): submitting the
  same parameters again addresses the same run. A succeeded run is returned
  as is, after its ``verify`` hooks still accept the recorded outputs; if an
  output was lost or damaged since (a deleted or corrupted file), the run is
  re-opened and exactly those tasks re-execute (audited as
  ``pipeline.repair``). An unfinished run is resumed.
* State lives in the registry (``pipeline_runs``, ``task_runs``); every
  transition is its own committed transaction, so a killed process leaves a
  truthful record (``running`` tasks are re-executed on resume - tasks are
  idempotent because the operations they call are content-addressed).
* A task with a ``verify`` hook whose key already succeeded in another run
  is reused when the hook accepts the recorded output. Tasks without a hook
  (checks such as parity or gates) always execute. Within a run, a succeeded
  row is trusted only if its stored task key equals the current key.
* Only :class:`TransientError` is retried, with bounded exponential backoff;
  other failures fail the task at once. Downstream tasks of a failed task are
  marked ``upstream_failed`` and not executed; independent tasks still run.
* The whole run holds the workspace writer lock (re-entrant for the tasks).
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any

from featureops.errors import (
    ConflictError,
    FeatureOpsError,
    InvalidInputError,
    NotFoundError,
    TransientError,
)
from featureops.failpoints import SimulatedCrash, maybe_fail
from featureops.hashing import canonical_json, content_digest, short_id
from featureops.locking import WriterLock, writer_lock_is_free
from featureops.timeutil import iso

if TYPE_CHECKING:
    from featureops.platform import Platform

MAX_ERROR_CHARS = 500


class _Keep:
    """Sentinel: leave a column unchanged."""


_KEEP = _Keep()
TASK_STATUSES = ("pending", "running", "succeeded", "failed", "upstream_failed")


@dataclass
class TaskContext:
    platform: Platform
    run_id: str
    task: str
    task_key: str
    params: dict[str, Any]
    upstream: dict[str, dict[str, Any]]
    attempt: int


TaskFn = Callable[[TaskContext], dict[str, Any]]
VerifyFn = Callable[["Platform", dict[str, Any]], bool]


@dataclass(frozen=True)
class Task:
    name: str
    fn: TaskFn
    deps: tuple[str, ...] = ()
    inputs: Mapping[str, Any] = field(default_factory=dict)
    retries: int = 2
    verify: VerifyFn | None = None


@dataclass(frozen=True)
class PipelineSpec:
    name: str
    version: int
    params: dict[str, Any]
    tasks: tuple[Task, ...]
    # parameters that are execution details, not identity (e.g. a file path whose
    # content digest is already a parameter)
    identity_exclude: tuple[str, ...] = ()

    def identity_params(self) -> dict[str, Any]:
        return {k: v for k, v in self.params.items() if k not in self.identity_exclude}

    def order(self) -> list[Task]:
        by_name = {t.name: t for t in self.tasks}
        if len(by_name) != len(self.tasks):
            raise InvalidInputError(f"pipeline {self.name}: duplicate task names")
        for t in self.tasks:
            missing = [d for d in t.deps if d not in by_name]
            if missing:
                raise InvalidInputError(f"task {t.name} depends on unknown tasks {missing}")
        out: list[Task] = []
        state: dict[str, int] = {}

        def visit(name: str, path: tuple[str, ...]) -> None:
            if state.get(name) == 2:
                return
            if state.get(name) == 1:
                raise InvalidInputError(f"pipeline {self.name}: cycle {' -> '.join(path)}")
            state[name] = 1
            for d in by_name[name].deps:
                visit(d, (*path, d))
            state[name] = 2
            out.append(by_name[name])

        for t in self.tasks:  # declaration order breaks ties deterministically
            visit(t.name, (t.name,))
        return out

    def run_id(self) -> str:
        return short_id(
            "prun",
            {"pipeline": self.name, "version": self.version, "params": self.identity_params()},
        )

    def task_keys(self) -> dict[str, str]:
        keys: dict[str, str] = {}
        for t in self.order():
            keys[t.name] = short_id(
                "tk",
                {
                    "pipeline": self.name,
                    "version": self.version,
                    "task": t.name,
                    "inputs": dict(t.inputs),
                    "deps": {d: keys[d] for d in t.deps},
                },
            )
        return keys


@dataclass
class TaskRecord:
    task: str
    task_key: str
    status: str
    attempts: int
    output: dict[str, Any] | None
    error: str | None
    started_at: str | None
    finished_at: str | None
    reused_from: str | None = None


@dataclass
class RunReport:
    run_id: str
    pipeline: str
    status: str  # succeeded | failed | already_succeeded | running
    params: dict[str, Any]
    tasks: list[TaskRecord]
    created_at: str
    updated_at: str
    interrupted: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def output(self, task: str) -> dict[str, Any]:
        for t in self.tasks:
            if t.task == task and t.output is not None:
                return t.output
        raise NotFoundError(f"task {task} has no output in run {self.run_id}")


class PipelineRunner:
    def __init__(
        self,
        platform: Platform,
        *,
        backoff_s: float = 0.5,
        max_backoff_s: float = 8.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.p = platform
        self.backoff_s = backoff_s
        self.max_backoff_s = max_backoff_s
        self.sleep = sleep

    # ---- public -------------------------------------------------------------
    def run(self, spec: PipelineSpec, *, resume_only: bool = False) -> RunReport:
        run_id = spec.run_id()
        keys = spec.task_keys()
        order = spec.order()
        with WriterLock(self.p.ws.lock_path):
            existing = self._run_row(run_id)
            if existing is None and resume_only:
                raise NotFoundError(f"pipeline run {run_id} not found")
            if existing is not None:
                if existing["config_digest"] != content_digest(spec.identity_params()):
                    raise ConflictError(f"run {run_id} exists with different parameters")
                if existing["status"] == "succeeded":
                    damaged = self._damaged_outputs(order, run_id, keys)
                    if not damaged:
                        report = self.status(run_id)
                        report.status = "already_succeeded"
                        return report
                    # an output this run produced was lost or damaged afterwards:
                    # re-open the run; the loop below re-executes exactly those tasks
                    with self.p.registry.tx() as tx:
                        tx.audit("pipeline.repair", run_id, {"tasks": damaged})
            self._start_run(spec, run_id, keys)
            outputs: dict[str, dict[str, Any]] = {}
            failed: set[str] = set()
            for t in order:
                rec = self._task_row(run_id, t.name)
                assert rec is not None
                if rec.task_key != keys[t.name]:
                    # the task's definition changed since this row was written: never
                    # trust its recorded state
                    self._reset_task(run_id, t.name, keys[t.name])
                    rec = self._task_row(run_id, t.name)
                    assert rec is not None
                if rec.status == "succeeded" and self._verified(t, rec.output):
                    outputs[t.name] = rec.output or {}
                    continue
                if any(d in failed for d in t.deps):
                    self._set_task(run_id, t.name, status="upstream_failed", error=None)
                    failed.add(t.name)
                    continue
                reused = self._reusable(keys[t.name], t, run_id)
                if reused is not None:
                    src_run, out = reused
                    self._set_task(
                        run_id,
                        t.name,
                        status="succeeded",
                        output={**out, "_reused_from": src_run},
                        error=None,
                        finished=True,
                    )
                    outputs[t.name] = out
                    continue
                ok, out = self._execute(spec, t, run_id, keys[t.name], rec.attempts, outputs)
                if ok:
                    outputs[t.name] = out
                else:
                    failed.add(t.name)
            final = "failed" if failed else "succeeded"
            self._finish_run(run_id, final, sorted(failed))
            return self.status(run_id)

    def resume(self, run_id: str, builder: Callable[[dict[str, Any]], PipelineSpec]) -> RunReport:
        row = self._run_row(run_id)
        if row is None:
            raise NotFoundError(f"pipeline run {run_id} not found")
        spec = builder(json.loads(row["detail"])["params"])
        if spec.run_id() != run_id:
            raise ConflictError("pipeline definition changed; the run cannot be resumed")
        return self.run(spec, resume_only=True)

    def status(self, run_id: str) -> RunReport:
        row = self._run_row(run_id)
        if row is None:
            raise NotFoundError(f"pipeline run {run_id} not found")
        detail = json.loads(row["detail"])
        with self.p.registry.read() as conn:
            rows = conn.execute(
                "SELECT task, task_key, status, attempts, output, error, started_at, finished_at "
                "FROM task_runs WHERE run_id=?",
                (run_id,),
            ).fetchall()
        by_task = {r[0]: r for r in rows}
        tasks = []
        for name in detail["order"]:
            r = by_task[name]
            out = json.loads(r[4]) if r[4] else None
            reused = out.pop("_reused_from", None) if isinstance(out, dict) else None
            tasks.append(TaskRecord(r[0], r[1], r[2], r[3], out, r[5], r[6], r[7], reused))
        interrupted = row["status"] == "running" and writer_lock_is_free(self.p.ws.lock_path)
        return RunReport(
            run_id,
            row["pipeline"],
            row["status"],
            detail["params"],
            tasks,
            row["created_at"],
            row["updated_at"],
            interrupted,
        )

    def list_runs(self, pipeline: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        sql = "SELECT run_id, pipeline, status, created_at, updated_at FROM pipeline_runs"
        args: tuple[Any, ...] = ()
        if pipeline:
            sql += " WHERE pipeline=?"
            args = (pipeline,)
        sql += " ORDER BY created_at DESC, run_id LIMIT ?"
        with self.p.registry.read() as conn:
            rows = conn.execute(sql, (*args, int(limit))).fetchall()
        return [
            {
                "run_id": r[0],
                "pipeline": r[1],
                "status": r[2],
                "created_at": r[3],
                "updated_at": r[4],
            }
            for r in rows
        ]

    # ---- execution ----------------------------------------------------------
    def _execute(
        self,
        spec: PipelineSpec,
        t: Task,
        run_id: str,
        key: str,
        prior_attempts: int,
        outputs: dict[str, dict[str, Any]],
    ) -> tuple[bool, dict[str, Any]]:
        attempts = prior_attempts
        for attempt in range(1, t.retries + 2):
            attempts += 1
            self._set_task(run_id, t.name, status="running", attempts=attempts, started=True)
            maybe_fail(f"pipeline.before.{t.name}")
            ctx = TaskContext(
                self.p,
                run_id,
                t.name,
                key,
                spec.params,
                {d: outputs[d] for d in t.deps},
                attempt,
            )
            try:
                out = t.fn(ctx)
                json.loads(canonical_json(out))  # outputs must be canonical JSON
            except SimulatedCrash:
                raise  # simulated process death: leave the task 'running'
            except TransientError as exc:
                if attempt <= t.retries:
                    self._set_task(run_id, t.name, status="running", error=_err(exc))
                    self.sleep(min(self.max_backoff_s, self.backoff_s * 2 ** (attempt - 1)))
                    continue
                self._set_task(run_id, t.name, status="failed", error=_err(exc), finished=True)
                return False, {}
            except Exception as exc:  # task failure is recorded, never swallowed silently
                self._set_task(run_id, t.name, status="failed", error=_err(exc), finished=True)
                return False, {}
            self._set_task(
                run_id, t.name, status="succeeded", output=out, error=None, finished=True
            )
            maybe_fail(f"pipeline.after.{t.name}")
            return True, out
        raise AssertionError("unreachable")

    def _damaged_outputs(self, order: list[Task], run_id: str, keys: dict[str, str]) -> list[str]:
        """Succeeded tasks with a ``verify`` hook whose recorded output fails it."""
        damaged = []
        for t in order:
            if t.verify is None:
                continue
            rec = self._task_row(run_id, t.name)
            if rec is None or rec.task_key != keys[t.name] or not self._verified(t, rec.output):
                damaged.append(t.name)
        return damaged

    def _verified(self, t: Task, output: dict[str, Any] | None) -> bool:
        if output is None:
            return False
        clean = {k: v for k, v in output.items() if k != "_reused_from"}
        return t.verify is None or t.verify(self.p, clean)

    def _reusable(self, key: str, t: Task, run_id: str) -> tuple[str, dict[str, Any]] | None:
        """Cross-run reuse is opt-in: only tasks with a ``verify`` hook qualify.

        Check-style tasks (snapshot verification, parity, gates, monitoring) have
        no hook and always execute, so their verdict is never carried over.
        """
        if t.verify is None:
            return None
        with self.p.registry.read() as conn:
            rows = conn.execute(
                "SELECT run_id, output FROM task_runs WHERE task_key=? AND status='succeeded' "
                "AND run_id<>? ORDER BY finished_at",
                (key, run_id),
            ).fetchall()
        for src, raw in rows:
            out = json.loads(raw) if raw else {}
            out.pop("_reused_from", None)
            if t.verify(self.p, out):
                return str(src), out
        return None

    def _reset_task(self, run_id: str, task: str, key: str) -> None:
        with self.p.registry.tx() as tx:
            tx.conn.execute(
                "UPDATE task_runs SET task_key=?, status='pending', output=NULL, error=NULL "
                "WHERE run_id=? AND task=?",
                (key, run_id, task),
            )

    # ---- persistence --------------------------------------------------------
    def _run_row(self, run_id: str) -> dict[str, Any] | None:
        with self.p.registry.read() as conn:
            row = conn.execute(
                "SELECT run_id, pipeline, config_digest, status, detail, created_at, updated_at "
                "FROM pipeline_runs WHERE run_id=?",
                (run_id,),
            ).fetchone()
        if row is None:
            return None
        cols = ("run_id", "pipeline", "config_digest", "status", "detail")
        return {**dict(zip(cols, row[:5], strict=True)), "created_at": row[5], "updated_at": row[6]}

    def _task_row(self, run_id: str, task: str) -> TaskRecord | None:
        with self.p.registry.read() as conn:
            r = conn.execute(
                "SELECT task, task_key, status, attempts, output, error, started_at, finished_at "
                "FROM task_runs WHERE run_id=? AND task=?",
                (run_id, task),
            ).fetchone()
        if r is None:
            return None
        return TaskRecord(r[0], r[1], r[2], r[3], json.loads(r[4]) if r[4] else None, *r[5:])

    def _start_run(self, spec: PipelineSpec, run_id: str, keys: dict[str, str]) -> None:
        detail = {
            "params": spec.params,
            "version": spec.version,
            "order": [t.name for t in spec.order()],
            "deps": {t.name: list(t.deps) for t in spec.tasks},
        }
        with self.p.registry.tx() as tx:
            now = tx.now()
            tx.conn.execute(
                "INSERT INTO pipeline_runs(run_id, pipeline, config_digest, status, detail, "
                "created_at, updated_at) VALUES (?,?,?,?,?,?,?) "
                "ON CONFLICT(run_id) DO UPDATE SET status='running', "
                "updated_at=excluded.updated_at",
                (
                    run_id,
                    spec.name,
                    content_digest(spec.identity_params()),
                    "running",
                    canonical_json(detail),
                    now,
                    now,
                ),
            )
            for t in spec.tasks:
                tx.conn.execute(
                    "INSERT OR IGNORE INTO task_runs(run_id, task, task_key, status, attempts) "
                    "VALUES (?,?,?,?,0)",
                    (run_id, t.name, keys[t.name], "pending"),
                )
            tx.audit("pipeline.start", run_id, {"pipeline": spec.name})

    def _set_task(
        self,
        run_id: str,
        task: str,
        *,
        status: str,
        attempts: int | None = None,
        output: dict[str, Any] | None = None,
        error: str | _Keep | None = _KEEP,
        started: bool = False,
        finished: bool = False,
    ) -> None:
        assert status in TASK_STATUSES
        sets = ["status=?"]
        args: list[Any] = [status]
        if attempts is not None:
            sets.append("attempts=?")
            args.append(attempts)
        if output is not None:
            sets.append("output=?")
            args.append(canonical_json(output))
        if not isinstance(error, _Keep):
            sets.append("error=?")
            args.append(error)
        now = iso(self.p.clock.now())
        if started:
            sets.append("started_at=?")
            args.append(now)
            sets.append("finished_at=NULL")
        if finished:
            sets.append("finished_at=?")
            args.append(now)
        with self.p.registry.tx() as tx:
            tx.conn.execute(
                f"UPDATE task_runs SET {', '.join(sets)} WHERE run_id=? AND task=?",
                (*args, run_id, task),
            )

    def _finish_run(self, run_id: str, status: str, failed: list[str]) -> None:
        with self.p.registry.tx() as tx:
            tx.conn.execute(
                "UPDATE pipeline_runs SET status=?, updated_at=? WHERE run_id=?",
                (status, tx.now(), run_id),
            )
            tx.audit("pipeline.finish", run_id, {"status": status, "failed": failed})


def _err(exc: BaseException) -> str:
    code = exc.code if isinstance(exc, FeatureOpsError) else type(exc).__name__
    msg = exc.message if isinstance(exc, FeatureOpsError) else str(exc)
    return f"{code}: {msg}"[:MAX_ERROR_CHARS]
