"""Built-in pipelines: ``refresh`` and ``train`` (``backfill`` lives in ``backfill``).

Parameters are resolved once, when a run is created (e.g. the source head
snapshot and the materialization ``as_of``), and frozen into the run. A
resume therefore never silently switches to newer data; new data means new
parameters, a new run id and new task keys.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from featureops.errors import GateFailedError, IncompatibleError, IntegrityError, NotFoundError
from featureops.hashing import file_sha256
from featureops.pipelines.runner import PipelineSpec, Task, TaskContext
from featureops.timeutil import ensure_utc, iso, parse_utc

if TYPE_CHECKING:
    import datetime as dt

    from featureops.platform import Platform


def registered_feature_set(p: Platform, params: dict[str, Any]) -> Any:
    reg = p.features.get(params["feature_set"])
    if reg.fingerprint != params["fingerprint"]:
        raise IncompatibleError(
            "feature set fingerprint changed since the run was created",
            details={"expected": params["fingerprint"], "actual": reg.fingerprint},
        )
    return reg


# ---------------------------------------------------------------- refresh
def refresh_params(
    p: Platform,
    feature_set: str,
    *,
    snapshot_id: str | None = None,
    as_of: dt.datetime | None = None,
    parity_sample: int = 500,
    reference_id: str | None = None,
) -> dict[str, Any]:
    reg = p.features.get(feature_set)
    snap_id = snapshot_id or p.snapshots.head(reg.definition.source)
    if snap_id is None:
        raise NotFoundError(f"source {reg.definition.source} has no snapshot")
    snap = p.snapshots.get_snapshot(snap_id)
    return {
        "feature_set": feature_set,
        "fingerprint": reg.fingerprint,
        "snapshot_id": snap_id,
        "as_of": iso(ensure_utc(as_of) if as_of is not None else snap.watermark),
        "parity_sample": int(parity_sample),
        **({"reference_id": reference_id} if reference_id else {}),
    }


def _verify_snapshot(ctx: TaskContext) -> dict[str, Any]:
    snap_id = ctx.params["snapshot_id"]
    problems = ctx.platform.snapshots.verify(snap_id)
    if problems:
        raise IntegrityError(
            f"snapshot {snap_id} failed verification", details={"problems": problems[:20]}
        )
    snap = ctx.platform.snapshots.get_snapshot(snap_id)
    return {
        "snapshot_id": snap_id,
        "files": len(snap.files),
        "rows": snap.row_count,
        "availability_watermark": iso(snap.watermark),
        "late_rows": int(snap.manifest.get("late_rows", 0)),
    }


def _materialize(ctx: TaskContext) -> dict[str, Any]:
    registered_feature_set(ctx.platform, ctx.params)
    rep = ctx.platform.materializer.materialize(
        ctx.params["feature_set"],
        parse_utc(ctx.params["as_of"], field="as_of"),
        ctx.params["snapshot_id"],
    )
    out = rep.to_dict()
    out.pop("duration_s", None)
    return out


def _generation_published(p: Platform, out: dict[str, Any]) -> bool:
    gen = p.online.find_generation(str(out.get("generation_id")))
    return gen is not None and gen.status == "published"


def _parity(ctx: TaskContext) -> dict[str, Any]:
    from featureops.materialize.parity import check_parity, sample_generation_keys

    p = ctx.platform
    reg = registered_feature_set(p, ctx.params)
    fs = reg.definition
    gen = p.online.get_generation(ctx.upstream["materialize"]["generation_id"])
    entity = p.snapshots.get_schema(fs.source, fs.source_schema_version).entity
    keys = sample_generation_keys(p.online, gen.generation_id, int(ctx.params["parity_sample"]))
    report = check_parity(p.retriever, p.online, reg, entity, keys, gen)
    out = report.to_dict()
    if not report.passed:
        raise GateFailedError(
            f"offline/online parity failed for {gen.generation_id}",
            details={"mismatches": report.mismatches, "examples": report.examples[:5]},
        )
    return out


def _monitor(ctx: TaskContext) -> dict[str, Any]:
    """Monitor the new generation; alerts are reported, they do not fail the run."""
    from featureops.monitoring.monitor import run_monitor

    rep = run_monitor(
        ctx.platform,
        ctx.params["reference_id"],
        generation_id=ctx.upstream["materialize"]["generation_id"],
    )
    return {
        "report_id": rep.report_id,
        "status": rep.status,
        "counts": rep.counts,
        "alerts": [f"{c.category}/{c.name}/{c.feature or '-'}" for c in rep.alerts()],
    }


def build_refresh(params: dict[str, Any]) -> PipelineSpec:
    snap = {"snapshot_id": params["snapshot_id"]}
    monitor: tuple[Task, ...] = ()
    if params.get("reference_id"):
        monitor = (
            Task(
                "monitor",
                _monitor,
                deps=("materialize", "parity"),
                inputs={"reference_id": params["reference_id"]},
            ),
        )
    return PipelineSpec(
        "refresh",
        1,
        params,
        (
            Task("verify_snapshot", _verify_snapshot, inputs=snap),
            Task(
                "materialize",
                _materialize,
                deps=("verify_snapshot",),
                inputs={
                    "feature_set": params["feature_set"],
                    "fingerprint": params["fingerprint"],
                    "as_of": params["as_of"],
                    **snap,
                },
                verify=_generation_published,
            ),
            Task(
                "parity",
                _parity,
                deps=("materialize",),
                inputs={"sample": params["parity_sample"]},
            ),
            *monitor,
        ),
    )


# ---------------------------------------------------------------- train
def train_params(
    p: Platform,
    feature_set: str,
    observations: Path,
    training_cutoff: dt.datetime,
    *,
    snapshot_id: str | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    reg = p.features.get(feature_set)
    snap_id = snapshot_id or p.snapshots.head(reg.definition.source)
    if snap_id is None:
        raise NotFoundError(f"source {reg.definition.source} has no snapshot")
    if not observations.is_file():
        raise NotFoundError("observations file not found")
    return {
        "feature_set": feature_set,
        "fingerprint": reg.fingerprint,
        "snapshot_id": snap_id,
        "observations_sha256": file_sha256(observations),
        "observations_path": str(observations),  # registry-local; not part of any artifact
        "training_cutoff": iso(ensure_utc(training_cutoff)),
        "seed": int(seed),
    }


def _build_dataset(ctx: TaskContext) -> dict[str, Any]:
    import pyarrow.parquet as pq

    from featureops.training.dataset import build_training_dataset

    p = ctx.platform
    reg = registered_feature_set(p, ctx.params)
    path = Path(ctx.params["observations_path"])
    if not path.is_file() or file_sha256(path) != ctx.params["observations_sha256"]:
        raise IntegrityError("observations file changed or disappeared since the run was created")
    ds = build_training_dataset(
        p.ws,
        p.registry,
        p.retriever,
        pq.read_table(path),
        reg,
        ctx.params["snapshot_id"],
        parse_utc(ctx.params["training_cutoff"], field="training_cutoff"),
        seed=ctx.params["seed"],
    )
    return {
        "dataset_id": ds.dataset_id,
        "rows": ds.manifest["rows"],
        "audit_passed": ds.manifest["audit"]["passed"],
    }


def _dataset_ok(p: Platform, out: dict[str, Any]) -> bool:
    from featureops.training.dataset import load_dataset

    try:
        load_dataset(p.ws, p.registry, str(out["dataset_id"]))
    except Exception:
        return False
    return True


def _train(ctx: TaskContext) -> dict[str, Any]:
    from featureops.training.dataset import load_dataset
    from featureops.training.model import train_models

    p = ctx.platform
    ds = load_dataset(p.ws, p.registry, ctx.upstream["build_dataset"]["dataset_id"])
    run = train_models(
        p.ws, p.registry, ds, seed=ctx.params["seed"], threads=p.cfg.limits.cpu_threads
    )
    return {
        "run_id": run.run_id,
        "selected_model": run.manifest["selected_model"],
        "test_pr_auc": run.manifest["test"]["pr_auc"],
    }


def _run_ok(p: Platform, out: dict[str, Any]) -> bool:
    from featureops.training.model import RUN_KIND

    obj = p.registry.find_object(RUN_KIND, str(out.get("run_id")))
    if obj is None:
        return False
    path = p.ws.resolve(str(obj.manifest["model_path"]))
    return path.is_file() and file_sha256(path) == obj.manifest["model_sha256"]


def _bundle_ok(p: Platform, out: dict[str, Any]) -> bool:
    from featureops.training.model import BUNDLE_KIND

    obj = p.registry.find_object(BUNDLE_KIND, str(out.get("bundle_id")))
    if obj is None:
        return False
    path = p.ws.resolve(str(obj.manifest["model_path"]))
    return path.is_file() and file_sha256(path) == obj.manifest["model_sha256"]


def _bundle(ctx: TaskContext) -> dict[str, Any]:
    from featureops.training.model import create_bundle

    b = create_bundle(ctx.platform.ws, ctx.platform.registry, ctx.upstream["train"]["run_id"])
    return {"bundle_id": b["bundle_id"], "model_name": b["model_name"]}


def _validate(ctx: TaskContext) -> dict[str, Any]:
    from featureops.serving.release import ReleaseManager

    report = ReleaseManager(ctx.platform).validate(ctx.upstream["bundle"]["bundle_id"])
    out = report.to_dict()
    if not report.passed:
        raise GateFailedError(
            "release gates failed",
            details={"failed": [g.name for g in report.gates if not g.passed]},
        )
    return out


def build_train(params: dict[str, Any]) -> PipelineSpec:
    # the dataset does not depend on the model seed (nor on where the file lives)
    ident = {k: v for k, v in params.items() if k not in ("observations_path", "seed")}
    return PipelineSpec(
        "train",
        1,
        params,
        (
            Task("build_dataset", _build_dataset, inputs=ident, verify=_dataset_ok),
            Task(
                "train",
                _train,
                deps=("build_dataset",),
                inputs={"seed": params["seed"]},
                verify=_run_ok,
            ),
            Task("bundle", _bundle, deps=("train",), verify=_bundle_ok),
            Task("validate", _validate, deps=("bundle",)),
        ),
        identity_exclude=("observations_path",),
    )


def builders() -> dict[str, Callable[[dict[str, Any]], PipelineSpec]]:
    from featureops.pipelines.backfill import build_backfill

    return {"refresh": build_refresh, "train": build_train, "backfill": build_backfill}
