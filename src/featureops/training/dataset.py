"""Immutable, point-in-time correct training datasets.

Steps
-----
1. Label eligibility: an observation enters training only if its label is
   non-null and ``label_available_at <= training_cutoff`` (and its
   prediction time is not after the cutoff).
2. Features via ``get_historical_features`` (as-known semantics). Labels are
   joined back afterwards by ``observation_id``; they never enter retrieval.
3. Temporal split by prediction time with an embargo between splits at least
   as long as the label horizon + label delay, so every training label was
   knowable before validation begins (and likewise validation -> test).
4. Leakage audit (see ``featureops.training.audit``) stored in the manifest.
5. Parquet + manifest written under ``datasets/<dataset_id>/``; manifest
   registered in the registry. ``dataset_id`` is derived from content.
"""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from pydantic import BaseModel, ConfigDict, Field

from featureops.contracts.observations import validate_observations
from featureops.errors import InvalidInputError
from featureops.fsutil import ensure_free_space
from featureops.hashing import canonical_json, file_sha256, short_id
from featureops.locking import WriterLock
from featureops.offline.historical import (
    CutoffPolicy,
    HistoricalRetriever,
    observations_digest,
)
from featureops.paths import Workspace
from featureops.registry.features import RegisteredFeatureSet
from featureops.registry.store import Registry
from featureops.timeutil import ensure_utc, iso, parse_duration

DATASET_KIND = "dataset"


class SplitPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    train_frac: float = Field(default=0.6, gt=0.1, lt=0.9)
    val_frac: float = Field(default=0.2, gt=0.05, lt=0.5)
    embargo: str = "48h"
    min_class_count: int = Field(default=5, ge=1)


@dataclass
class TrainingDataset:
    dataset_id: str
    manifest: dict[str, Any]
    table: pa.Table

    def split(self, name: str) -> pa.Table:
        return self.table.filter(pc.equal(self.table.column("split"), name))


def label_digest(obs: pa.Table) -> str:
    rows = obs.select(["observation_id", "label", "label_available_at"]).sort_by(
        [("observation_id", "ascending")]
    )
    return short_id("lbl", [list(r.values()) for r in rows.to_pylist()], length=32)


def assign_splits(
    times: pa.ChunkedArray, policy: SplitPolicy
) -> tuple[list[str | None], dict[str, Any]]:
    uniq = sorted(set(times.to_pylist()))
    if len(uniq) < 6:
        raise InvalidInputError("need at least 6 distinct prediction times for a temporal split")
    b1 = uniq[int(len(uniq) * policy.train_frac)]
    b2 = uniq[int(len(uniq) * (policy.train_frac + policy.val_frac))]
    gap = parse_duration(policy.embargo)
    out: list[str | None] = []
    for t in times.to_pylist():
        if t < b1 - gap:
            out.append("train")
        elif b1 <= t < b2 - gap:
            out.append("validation")
        elif t >= b2:
            out.append("test")
        else:
            out.append(None)  # embargoed
    return out, {"validation_start": iso(b1), "test_start": iso(b2), "embargo": policy.embargo}


def build_training_dataset(
    ws: Workspace,
    registry: Registry,
    retriever: HistoricalRetriever,
    observations: pa.Table,
    reg: RegisteredFeatureSet,
    snapshot_id: str,
    training_cutoff: dt.datetime,
    split_policy: SplitPolicy | None = None,
    *,
    audit_sample: int = 200,
    seed: int = 0,
    kind: str = "point_in_time",
    features_override: pa.Table | None = None,
) -> TrainingDataset:
    from featureops.training.audit import leakage_audit

    policy = split_policy or SplitPolicy()
    cutoff = ensure_utc(training_cutoff)
    fs = reg.definition
    schema = retriever.snapshots.get_schema(fs.source, fs.source_schema_version)
    obs = validate_observations(observations, schema.entity, require_label=True)
    n_in = obs.num_rows
    eligible = pc.and_(
        pc.and_(pc.is_valid(obs.column("label")), pc.is_valid(obs.column("label_available_at"))),
        pc.less_equal(
            obs.column("label_available_at"),
            pa.scalar(cutoff, obs.schema.field("label_available_at").type),
        ),
    )
    eligible = pc.and_(
        eligible,
        pc.less_equal(
            obs.column("prediction_time"),
            pa.scalar(cutoff, obs.schema.field("prediction_time").type),
        ),
    )
    obs = obs.filter(eligible)
    excluded_label = n_in - obs.num_rows
    if obs.num_rows == 0:
        raise InvalidInputError("no observations with labels available by the training cutoff")
    spine = obs.drop_columns(["label", "label_available_at"])
    watermark = retriever.snapshots.get_snapshot(snapshot_id).watermark
    max_cutoff = pc.max(spine.column("cutoff_time")).as_py()
    if max_cutoff > watermark:
        raise InvalidInputError(
            "observation cutoffs extend beyond the snapshot's availability watermark; "
            "features at those cutoffs could change when missing batches arrive",
            details={
                "reason": "cutoff_beyond_watermark",
                "max_cutoff": iso(max_cutoff),
                "availability_watermark": iso(watermark),
                "snapshot_id": snapshot_id,
            },
        )
    identity = {
        "kind": kind,
        "feature_set": reg.version_id,
        "fingerprint": reg.fingerprint,
        "snapshot_id": snapshot_id,
        "observations_digest": observations_digest(spine, schema.entity.key_names),
        "label_digest": label_digest(obs),
        "training_cutoff": iso(cutoff),
        "split_policy": policy.model_dump(mode="json"),
        "cutoff_policy": "as_known" if features_override is None else "override",
    }
    dataset_id = short_id("ds", identity)
    if registry.find_object(DATASET_KIND, dataset_id) is not None:
        # immutable: reuse the verified existing artifact (never rewrite it)
        return load_dataset(ws, registry, dataset_id)
    if features_override is None:
        res = retriever.get_historical_features(
            spine, reg, {fs.source: snapshot_id}, CutoffPolicy("as_known")
        )
        feats, lineage = res.table, res.lineage
    else:  # negative-control path: precomputed (possibly leaky) features
        feats = features_override
        lineage = {
            "note": "features supplied by negative control",
            "snapshots": {fs.source: snapshot_id},
        }
    labels = obs.select(["observation_id", "label", "label_available_at"])
    order = {oid: i for i, oid in enumerate(feats.column("observation_id").to_pylist())}
    idx = pa.array([order[o] for o in labels.column("observation_id").to_pylist()], pa.int64())
    feats = feats.take(idx)
    table = feats.append_column("label", labels.column("label")).append_column(
        "label_available_at", labels.column("label_available_at")
    )
    splits, boundaries = assign_splits(table.column("prediction_time"), policy)
    split_arr = pa.array(splits, pa.string())
    embargoed = int(pc.sum(pc.cast(pc.is_null(split_arr), pa.int64())).as_py() or 0)
    table = table.append_column("split", split_arr).filter(pc.is_valid(split_arr))
    split_stats: dict[str, Any] = {}
    for name in ("train", "validation", "test"):
        part = table.filter(pc.equal(table.column("split"), name))
        y = part.column("label").to_pylist()
        pos = int(sum(1 for v in y if v == 1))
        times = part.column("prediction_time")
        split_stats[name] = {
            "rows": part.num_rows,
            "positives": pos,
            "prevalence": (pos / part.num_rows) if part.num_rows else None,
            "min_prediction_time": iso(pc.min(times).as_py()) if part.num_rows else None,
            "max_prediction_time": iso(pc.max(times).as_py()) if part.num_rows else None,
        }
        if part.num_rows == 0 or min(pos, part.num_rows - pos) < policy.min_class_count:
            raise InvalidInputError(
                f"split {name} lacks both classes (rows={part.num_rows}, positives={pos}); "
                "use more data or a different split policy",
                details=split_stats,
            )
    audit = leakage_audit(
        table, reg, retriever, snapshot_id, cutoff, policy, sample=audit_sample, seed=seed
    )
    feature_cols = list(fs.feature_names)
    null_rates = {c: round(table.column(c).null_count / table.num_rows, 6) for c in feature_cols}
    out_dir = ws.datasets_dir / dataset_id
    out_dir.mkdir(parents=True, exist_ok=True)
    data_path = out_dir / "data.parquet"
    ensure_free_space(out_dir, table.nbytes)
    pq.write_table(table, data_path)
    manifest = {
        "dataset_id": dataset_id,
        **identity,
        "path": ws.rel(data_path),
        "sha256": file_sha256(data_path),
        "rows": table.num_rows,
        "input_observations": n_in,
        "excluded_label_unavailable": excluded_label,
        "embargoed_rows": embargoed,
        "source_watermark": iso(watermark),
        "features": [{"name": f.name, "dtype": f.dtype} for f in fs.features],
        "null_rates": null_rates,
        "splits": split_stats,
        "split_boundaries": boundaries,
        "lineage": lineage,
        "audit": audit,
        "seed": seed,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(json.loads(canonical_json(manifest)), indent=2), encoding="utf-8"
    )
    with WriterLock(ws.lock_path), registry.tx() as tx:
        if tx.put_object(
            DATASET_KIND, dataset_id, manifest, name=reg.version_id, identity=identity
        ):
            tx.audit(
                "dataset.build",
                dataset_id,
                {"rows": table.num_rows, "audit_passed": audit["passed"]},
            )
    return TrainingDataset(dataset_id, manifest, table)


def load_dataset(ws: Workspace, registry: Registry, dataset_id: str) -> TrainingDataset:
    from featureops.errors import IntegrityError

    obj = registry.get_object(DATASET_KIND, dataset_id)
    path = ws.resolve(str(obj.manifest["path"]))
    if file_sha256(path) != obj.manifest["sha256"]:
        raise IntegrityError(f"dataset {dataset_id} file checksum mismatch")
    return TrainingDataset(dataset_id, obj.manifest, pq.read_table(path))
