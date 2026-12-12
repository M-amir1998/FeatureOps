"""Model release: explicit gates, atomic promotion, rollback.

States: ``candidate`` -> ``validated`` -> ``active`` -> ``archived``.
A candidate becomes active only through ``promote`` after passing gates:

1. artifact integrity (checksum, location, library version, loads);
2. feature compatibility (bundle fingerprint/features == registered feature
   set == current online generation);
3. leakage audit passed and dataset is point-in-time (not a negative control);
4. offline/online parity on a fixed sample of entities;
5. validation metric vs. the dummy baseline (demo threshold, not a
   production quality guarantee);
6. inference smoke test through the online feature path.

Promotion is one registry transaction (compare-and-set of the deployment
pointer). Drift never triggers retraining or promotion automatically.
"""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass, field
from typing import Any

from featureops.errors import ConflictError, GateFailedError, IncompatibleError, NotFoundError
from featureops.hashing import short_id
from featureops.locking import WriterLock
from featureops.materialize.parity import check_parity
from featureops.platform import Platform
from featureops.training.model import BUNDLE_KIND, feature_matrix, load_bundle_model

DEPLOYMENT_POINTER = "deployment:default"
GATE_KIND = "gate_report"


@dataclass
class GateResult:
    name: str
    passed: bool
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass
class GateReport:
    bundle_id: str
    generation_id: str | None
    passed: bool
    gates: list[GateResult]

    def to_dict(self) -> dict[str, Any]:
        return {
            "bundle_id": self.bundle_id,
            "generation_id": self.generation_id,
            "passed": self.passed,
            "gates": [asdict(g) for g in self.gates],
        }


class ReleaseManager:
    def __init__(
        self, platform: Platform, *, min_pr_auc_lift: float = 0.02, parity_sample: int = 200
    ) -> None:
        self.p = platform
        self.min_pr_auc_lift = min_pr_auc_lift
        self.parity_sample = parity_sample

    def bundle(self, bundle_id: str) -> dict[str, Any]:
        return self.p.registry.get_object(BUNDLE_KIND, bundle_id).manifest

    def status(self, bundle_id: str) -> str | None:
        return self.p.registry.get_status(BUNDLE_KIND, bundle_id)

    def list_bundles(self) -> list[dict[str, Any]]:
        active = self.active()
        out = []
        for obj in self.p.registry.list_objects(BUNDLE_KIND):
            m = obj.manifest
            out.append(
                {
                    "bundle_id": obj.id,
                    "status": self.status(obj.id),
                    "feature_set": m["feature_set"],
                    "model": m["model_name"],
                    "val_pr_auc": m["metrics"]["validation"]["pr_auc"],
                    "active": active is not None and active["bundle_id"] == obj.id,
                    "created_at": m["created_at"],
                }
            )
        return out

    def active(self) -> dict[str, Any] | None:
        ptr = self.p.registry.get_pointer(DEPLOYMENT_POINTER)
        if ptr is None:
            return None
        return {"bundle_id": ptr.value, "seq": ptr.seq, "updated_at": ptr.updated_at, **ptr.detail}

    # ---- gates -------------------------------------------------------------
    def _compat(self, m: dict[str, Any]) -> GateResult:
        reg = self.p.features.get(m["feature_set"])
        fs = reg.definition
        expected = [{"name": f.name, "dtype": f.dtype} for f in fs.features]
        gen = self.p.online.current(m["feature_set"])
        detail: dict[str, Any] = {
            "registered_fingerprint": reg.fingerprint,
            "bundle_fingerprint": m["fingerprint"],
            "generation_id": gen.generation_id if gen else None,
        }
        ok = reg.fingerprint == m["fingerprint"] and m["features"] == expected
        if gen is None:
            detail["error"] = "no published online generation"
            ok = False
        else:
            ok = (
                ok
                and gen.fingerprint == m["fingerprint"]
                and gen.feature_names == [f["name"] for f in m["features"]]
                and gen.dtypes == [f["dtype"] for f in m["features"]]
            )
        return GateResult("feature_compatibility", ok, detail)

    def _sample_keys(self, gen_id: str, n: int, seed: int = 0) -> list[str]:
        import sqlite3

        conn = sqlite3.connect(self.p.ws.online_path)
        try:
            keys = [
                r[0]
                for r in conn.execute(
                    "SELECT entity_key FROM feature_rows WHERE generation_id=? ORDER BY entity_key",
                    (gen_id,),
                )
            ]
        finally:
            conn.close()
        rnd = random.Random(seed)
        return sorted(rnd.sample(keys, min(n, len(keys))))

    def validate(self, bundle_id: str) -> GateReport:
        m = self.bundle(bundle_id)
        gates: list[GateResult] = []
        try:
            model = load_bundle_model(self.p.ws, m)
            gates.append(GateResult("artifact_integrity", True, {"sha256": m["model_sha256"][:16]}))
        except Exception as exc:
            model = None
            gates.append(GateResult("artifact_integrity", False, {"error": str(exc)}))
        compat = self._compat(m)
        gates.append(compat)
        gates.append(
            GateResult(
                "leakage_audit",
                bool(m["audit_passed"]) and m["dataset_kind"] == "point_in_time",
                {"audit_passed": m["audit_passed"], "dataset_kind": m["dataset_kind"]},
            )
        )
        gen = self.p.online.current(m["feature_set"])
        gen_id = gen.generation_id if gen else None
        if gen is not None and compat.passed:
            reg = self.p.features.get(m["feature_set"])
            fs = reg.definition
            entity = self.p.snapshots.get_schema(fs.source, fs.source_schema_version).entity
            keys = self._sample_keys(gen.generation_id, self.parity_sample)
            unknown = (
                entity.encode(
                    ["__gate_unknown_entity__"]
                    if entity.keys[0].dtype == "string"
                    else [-987654321]
                )
                if len(entity.keys) == 1
                else None
            )
            parity = check_parity(
                self.p.retriever,
                self.p.online,
                reg,
                entity,
                keys + ([unknown] if unknown else []),
                gen,
            )
            gates.append(
                GateResult(
                    "offline_online_parity",
                    parity.passed,
                    {
                        "compared_entities": parity.compared_entities,
                        "compared_values": parity.compared_values,
                        "mismatches": parity.mismatches,
                        "examples": parity.examples[:3],
                    },
                )
            )
        else:
            gates.append(
                GateResult(
                    "offline_online_parity",
                    False,
                    {"error": "skipped: incompatible or no generation"},
                )
            )
        val, base = m["metrics"]["validation"], m["metrics"]["validation_baseline"]
        lift = (val["pr_auc"] or 0.0) - (base["pr_auc"] or 0.0)
        gates.append(
            GateResult(
                "validation_metric",
                lift >= self.min_pr_auc_lift and (val["roc_auc"] or 0) > 0.5,
                {
                    "val_pr_auc": val["pr_auc"],
                    "baseline_pr_auc": base["pr_auc"],
                    "min_lift": self.min_pr_auc_lift,
                    "note": "synthetic demo threshold",
                },
            )
        )
        if model is not None and gen is not None and compat.passed:
            keys = self._sample_keys(gen.generation_id, 20, seed=1)
            res = self.p.online.get_features(keys, m["feature_set"], gen.generation_id)
            rows = [r.values or {} for r in res.records]
            probs = model.predict_proba(feature_matrix(rows, m["features"]))[:, 1]
            ok = len(probs) == len(keys) and all(
                0.0 <= p <= 1.0 and math.isfinite(p) for p in probs
            )
            gates.append(GateResult("inference_smoke", ok, {"rows": len(keys)}))
        else:
            gates.append(GateResult("inference_smoke", False, {"error": "skipped"}))
        passed = all(g.passed for g in gates)
        report = GateReport(bundle_id, gen_id, passed, gates)
        rid = short_id(
            "gate",
            {"bundle": bundle_id, "generation": gen_id, "at": self.p.clock.now().isoformat()},
        )
        with WriterLock(self.p.ws.lock_path), self.p.registry.tx() as tx:
            tx.put_object(GATE_KIND, rid, report.to_dict(), name=bundle_id)
            cur = tx.get_status(BUNDLE_KIND, bundle_id)
            if passed and cur == "candidate":
                tx.set_status(BUNDLE_KIND, bundle_id, "validated")
            tx.audit("bundle.validate", bundle_id, {"passed": passed, "gate_report": rid})
        return report

    # ---- promotion / rollback ---------------------------------------------------
    def promote(
        self, bundle_id: str, *, actor: str | None = None, reason: str = ""
    ) -> dict[str, Any]:
        status = self.status(bundle_id)
        if status is None:
            raise NotFoundError(f"bundle {bundle_id} not found")
        if status not in ("validated", "archived"):
            raise GateFailedError(f"bundle {bundle_id} is {status}; run validate first")
        m = self.bundle(bundle_id)
        load_bundle_model(self.p.ws, m)  # re-verify artifact at promotion time
        compat = self._compat(m)
        if not compat.passed:
            raise IncompatibleError(
                "bundle incompatible with current online generation", details=compat.detail
            )
        return self._switch(bundle_id, m, compat.detail["generation_id"], "promote", actor, reason)

    def _switch(
        self,
        bundle_id: str,
        m: dict[str, Any],
        gen_id: str | None,
        action: str,
        actor: str | None,
        reason: str,
    ) -> dict[str, Any]:
        with WriterLock(self.p.ws.lock_path), self.p.registry.tx() as tx:
            cur = tx.get_pointer(DEPLOYMENT_POINTER)
            prev = cur.value if cur else None
            if prev == bundle_id:
                raise ConflictError(f"bundle {bundle_id} is already active")
            detail = {
                "feature_set": m["feature_set"],
                "fingerprint": m["fingerprint"],
                "generation_at_switch": gen_id,
                "previous_bundle_id": prev,
                "action": action,
            }
            ptr = tx.set_pointer(DEPLOYMENT_POINTER, bundle_id, expected=prev, detail=detail)
            if prev:
                tx.set_status(BUNDLE_KIND, prev, "archived")
            tx.set_status(BUNDLE_KIND, bundle_id, "active")
            tx.audit(
                f"deployment.{action}",
                bundle_id,
                {"previous": prev, "generation": gen_id, "reason": reason},
                actor=actor,
            )
        return {"bundle_id": bundle_id, "seq": ptr.seq, **detail}

    def rollback(
        self, to_bundle_id: str | None = None, *, actor: str | None = None, reason: str = ""
    ) -> dict[str, Any]:
        cur = self.active()
        if cur is None:
            raise NotFoundError("no active deployment to roll back")
        target = to_bundle_id or cur.get("previous_bundle_id")
        if not target:
            raise NotFoundError("no previous bundle recorded; specify --to")
        if self.status(target) not in ("archived", "validated"):
            raise GateFailedError(f"bundle {target} is not a retained, validated bundle")
        m = self.bundle(target)
        load_bundle_model(self.p.ws, m)
        compat = self._compat(m)
        if not compat.passed:
            raise IncompatibleError(
                "rollback target is incompatible with the current online generation; "
                "roll back or rebuild the generation first",
                details=compat.detail,
            )
        return self._switch(target, m, compat.detail["generation_id"], "rollback", actor, reason)

    def history(self, limit: int = 50) -> list[dict[str, Any]]:
        return [
            e
            for e in self.p.registry.audit_log(limit=limit * 4)
            if str(e["kind"]).startswith("deployment.")
        ][:limit]
