"""Prediction service (transport-independent; used by the API and the CLI).

Per request:

1. resolve the active deployment once and use the cached, verified bundle
   (reloaded only when the deployment pointer changes);
2. resolve the current online generation once and read all entities from
   that pinned generation;
3. reject incompatible generations (fingerprint / feature order / dtypes);
   never fall back to another model, version or zero values;
4. enforce freshness: the online store represents ``as_of``; request times
   before ``as_of`` are rejected (no online time travel) and generations older
   than the feature set TTL are stale (rejected or flagged per bundle policy);
5. missing entities follow the bundle policy (empty-history values computed
   by the same SQL at materialization time, or rejection);
6. apply the frozen sklearn pipeline and threshold.
"""

from __future__ import annotations

import datetime as dt
import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Any

from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from featureops.contracts.entities import EntityDef
from featureops.errors import (
    IncompatibleError,
    InvalidInputError,
    MissingEntityError,
    NotFoundError,
    StaleFeatureError,
)
from featureops.metrics import Metrics
from featureops.platform import Platform
from featureops.serving.release import DEPLOYMENT_POINTER
from featureops.timeutil import ensure_utc, iso, parse_duration, parse_utc
from featureops.training.model import BUNDLE_KIND, feature_matrix, load_bundle_model


@dataclass
class Prediction:
    entity_key: str
    probability: float
    predicted_class: int
    reason_codes: list[str] = field(default_factory=list)


@dataclass
class PredictionResponse:
    bundle_id: str
    model_name: str
    feature_set_version: str
    generation_id: str
    generation_as_of: str
    feature_age_seconds: float
    deployment_seq: int
    predictions: list[Prediction]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class _Loaded:
    seq: int
    bundle_id: str
    manifest: dict[str, Any]
    model: Pipeline
    entity: EntityDef


class PredictionService:
    def __init__(self, platform: Platform, metrics: Metrics | None = None) -> None:
        self.p = platform
        self.metrics = metrics or Metrics()
        self._lock = threading.Lock()
        self._loaded: _Loaded | None = None

    def _active(self) -> _Loaded:
        ptr = self.p.registry.get_pointer(DEPLOYMENT_POINTER)
        if ptr is None:
            raise NotFoundError("no active model deployment")
        with self._lock:
            if self._loaded is not None and self._loaded.seq == ptr.seq:
                return self._loaded
            manifest = self.p.registry.get_object(BUNDLE_KIND, ptr.value).manifest
            model = load_bundle_model(self.p.ws, manifest)
            fs = self.p.features.get(manifest["feature_set"]).definition
            entity = self.p.snapshots.get_schema(fs.source, fs.source_schema_version).entity
            self._loaded = _Loaded(ptr.seq, ptr.value, manifest, model, entity)
            self.metrics.inc("featureops_model_reloads_total")
            return self._loaded

    def active_metadata(self) -> dict[str, Any]:
        loaded = self._active()
        m = loaded.manifest
        gen = self.p.online.current(m["feature_set"])
        return {
            "bundle_id": loaded.bundle_id,
            "deployment_seq": loaded.seq,
            "model_name": m["model_name"],
            "feature_set_version": m["feature_set"],
            "fingerprint": m["fingerprint"],
            "features": m["features"],
            "threshold": m["threshold"],
            "missing_entity_policy": m["missing_entity_policy"],
            "stale_policy": m["stale_policy"],
            "generation_id": gen.generation_id if gen else None,
            "generation_as_of": gen.as_of if gen else None,
            "validation_pr_auc": m["metrics"]["validation"]["pr_auc"],
            "synthetic_data": True,
        }

    def readiness(self) -> tuple[bool, dict[str, Any]]:
        try:
            loaded = self._active()
            gen = self.p.online.current(loaded.manifest["feature_set"])
            if gen is None:
                return False, {"reason": "no published generation"}
            if gen.fingerprint != loaded.manifest["fingerprint"]:
                return False, {"reason": "generation incompatible with active bundle"}
            return True, {"bundle_id": loaded.bundle_id, "generation_id": gen.generation_id}
        except Exception as exc:
            return False, {"reason": type(exc).__name__, "message": str(exc)[:200]}

    def predict(
        self,
        entities: list[list[Any]],
        request_time: dt.datetime | None = None,
        *,
        max_entities: int = 500,
    ) -> PredictionResponse:
        started = time.monotonic()
        if not entities:
            raise InvalidInputError("at least one entity is required")
        if len(entities) > max_entities:
            raise InvalidInputError(f"too many entities (max {max_entities})")
        loaded = self._active()
        m = loaded.manifest
        keys = [loaded.entity.encode(e) for e in entities]
        fsv = m["feature_set"]
        gen = self.p.online.current(fsv)
        if gen is None:
            raise NotFoundError(f"no published generation for {fsv}")
        if (
            gen.fingerprint != m["fingerprint"]
            or gen.feature_names != [f["name"] for f in m["features"]]
            or gen.dtypes != [f["dtype"] for f in m["features"]]
        ):
            self.metrics.inc("featureops_predict_errors_total", reason="incompatible")
            raise IncompatibleError(
                "online generation does not match the active bundle",
                details={"bundle": loaded.bundle_id, "generation": gen.generation_id},
            )
        now = ensure_utc(request_time) if request_time else self.p.clock.now()
        as_of = parse_utc(gen.as_of)
        if now < as_of:
            raise InvalidInputError(
                "request time precedes the materialized as_of; online time travel is not "
                "supported - use offline historical retrieval",
                details={"request_time": iso(now), "as_of": gen.as_of},
            )
        age = (now - as_of).total_seconds()
        ttl = parse_duration(str(gen.manifest["ttl"])).total_seconds()
        stale = age > ttl
        if stale and m["stale_policy"] == "reject":
            self.metrics.inc("featureops_predict_errors_total", reason="stale")
            raise StaleFeatureError(
                "online features are stale for this request",
                details={"age_seconds": age, "ttl_seconds": ttl, "generation": gen.generation_id},
            )
        read = self.p.online.get_features(
            keys, fsv, gen.generation_id, max_keys=max(max_entities, 1)
        )
        empty = dict(zip(gen.feature_names, gen.manifest["empty_history_values"], strict=True))
        rows, reasons = [], []
        for rec in read.records:
            codes = ["stale_features_flagged"] if stale else []
            if rec.status == "missing_entity":
                if m["missing_entity_policy"] == "reject":
                    self.metrics.inc("featureops_predict_errors_total", reason="missing_entity")
                    raise MissingEntityError(
                        "entity has no materialized features",
                        details={"entity_key": rec.entity_key},
                    )
                codes.append("missing_entity_empty_history")
                self.metrics.inc("featureops_missing_entities_total", feature_set=fsv)
                rows.append(empty)
            else:
                rows.append(rec.values or {})
            reasons.append(codes)
        with threadpool_limits(limits=self.p.cfg.limits.cpu_threads):
            probs = loaded.model.predict_proba(feature_matrix(rows, m["features"]))[:, 1]
        thr = float(m["threshold"])
        preds = [
            Prediction(k, float(p), int(p >= thr), r)
            for k, p, r in zip(keys, probs, reasons, strict=True)
        ]
        self.metrics.inc("featureops_predictions_total", float(len(preds)), feature_set=fsv)
        self.metrics.observe("featureops_predict_seconds", time.monotonic() - started)
        self.metrics.set("featureops_generation_age_seconds", age, feature_set=fsv)
        return PredictionResponse(
            loaded.bundle_id,
            m["model_name"],
            fsv,
            gen.generation_id,
            gen.as_of,
            age,
            loaded.seq,
            preds,
        )
