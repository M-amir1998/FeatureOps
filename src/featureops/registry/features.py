"""Feature set registration: immutable versions, fingerprints, compatibility."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from featureops.contracts.features import (
    TRANSFORM_VERSION,
    FeatureSetDef,
    classify_changes,
    diff_feature_sets,
    require_valid,
)
from featureops.contracts.schema import SourceSchema
from featureops.errors import ConflictError, IncompatibleError, NotFoundError
from featureops.registry.store import Registry

KIND = "feature_set"


@dataclass(frozen=True)
class RegisteredFeatureSet:
    definition: FeatureSetDef
    fingerprint: str
    source_fingerprint: str
    compatibility: str
    created: bool
    changes: list[dict[str, Any]]

    @property
    def version_id(self) -> str:
        return self.definition.version_id


class FeatureRegistry:
    def __init__(self, registry: Registry) -> None:
        self.registry = registry

    def register(
        self, fs: FeatureSetDef, schema: SourceSchema, *, allow_breaking: bool = False
    ) -> RegisteredFeatureSet:
        require_valid(fs, schema)
        src_fp = schema.fingerprint()
        fingerprint = fs.fingerprint(src_fp)
        existing = self.registry.find_object(KIND, fs.version_id)
        if existing is not None:
            if existing.manifest["fingerprint"] != fingerprint:
                raise ConflictError(
                    f"{fs.version_id} is already registered with different semantics; "
                    "publish a new version instead",
                    details={"registered": existing.manifest["fingerprint"], "new": fingerprint},
                )
            return RegisteredFeatureSet(
                fs,
                fingerprint,
                src_fp,
                existing.manifest["compatibility"],
                False,
                existing.manifest["changes"],
            )
        previous = [v for v in self.list(fs.name) if v.definition.version < fs.version]
        later = [v for v in self.list(fs.name) if v.definition.version > fs.version]
        if later:
            raise ConflictError(f"cannot register {fs.version_id}: a later version already exists")
        changes: list[dict[str, Any]] = []
        compatibility = "initial"
        if previous:
            prev = max(previous, key=lambda v: v.definition.version)
            changes = diff_feature_sets(prev.definition, fs)
            compatibility = classify_changes(changes)
            if compatibility == "breaking" and not allow_breaking:
                raise IncompatibleError(
                    f"{fs.version_id} has breaking changes vs {prev.version_id}; "
                    "pass allow_breaking to publish it as a new version",
                    details={"changes": changes},
                )
        manifest = {
            "version_id": fs.version_id,
            "fingerprint": fingerprint,
            "source_fingerprint": src_fp,
            "transform_version": TRANSFORM_VERSION,
            "compatibility": compatibility,
            "changes": changes,
            "definition": fs.model_dump(mode="json"),
        }
        identity = {"version_id": fs.version_id, "fingerprint": fingerprint}
        with self.registry.tx() as tx:
            tx.put_object(
                "source_schema",
                f"{schema.source_id}@v{schema.schema_version}",
                schema.model_dump(mode="json"),
                name=schema.source_id,
            )
            created = tx.put_object(KIND, fs.version_id, manifest, name=fs.name, identity=identity)
            if created:
                tx.audit(
                    "feature_set.register",
                    fs.version_id,
                    {"fingerprint": fingerprint, "compatibility": compatibility},
                )
        return RegisteredFeatureSet(fs, fingerprint, src_fp, compatibility, created, changes)

    def _from_manifest(self, m: dict[str, Any], created: bool = False) -> RegisteredFeatureSet:
        return RegisteredFeatureSet(
            FeatureSetDef.model_validate(m["definition"]),
            m["fingerprint"],
            m["source_fingerprint"],
            m["compatibility"],
            created,
            m["changes"],
        )

    def get(self, version_id: str) -> RegisteredFeatureSet:
        obj = self.registry.find_object(KIND, version_id)
        if obj is None:
            raise NotFoundError(f"feature set {version_id} not registered")
        return self._from_manifest(obj.manifest)

    def list(self, name: str | None = None) -> list[RegisteredFeatureSet]:
        objs = self.registry.list_objects(KIND, name=name)
        out = [self._from_manifest(o.manifest) for o in objs]
        return sorted(out, key=lambda r: (r.definition.name, r.definition.version))

    def latest(self, name: str) -> RegisteredFeatureSet:
        versions = self.list(name)
        if not versions:
            raise NotFoundError(f"no versions of feature set {name}")
        return versions[-1]

    def describe(self, version_id: str) -> dict[str, Any]:
        r = self.get(version_id)
        fs = r.definition
        return {
            "version_id": fs.version_id,
            "fingerprint": r.fingerprint,
            "entity": fs.entity,
            "source": f"{fs.source}@v{fs.source_schema_version}",
            "ttl": fs.ttl,
            "window_upper": fs.window_upper,
            "compatibility": r.compatibility,
            "owner": fs.owner,
            "features": [
                {
                    "name": f.name,
                    "transform": f.transform,
                    "field": f.field,
                    "window": f.window,
                    "filters": [flt.model_dump(mode="json") for flt in f.filters],
                    "inputs": list(f.inputs) if f.inputs else None,
                    "dtype": f.dtype,
                    "missing": f.missing.model_dump(mode="json"),
                    "description": f.description,
                }
                for f in fs.features
            ],
        }

    def diff(self, a: str, b: str) -> dict[str, Any]:
        old, new = self.get(a).definition, self.get(b).definition
        changes = diff_feature_sets(old, new)
        return {"from": a, "to": b, "compatibility": classify_changes(changes), "changes": changes}
