"""Load a declarative feature repository (YAML, ``safe_load`` only).

Layout::

    feature_repo/
      entities.yaml            # {entities: [{name, keys: [{name, dtype}]}]}
      sources/<source>.yaml    # source schema, entity referenced by name
      feature_sets/<name>_v<N>.yaml
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from featureops.contracts.entities import EntityDef
from featureops.contracts.features import FeatureSetDef
from featureops.contracts.schema import SourceSchema
from featureops.errors import InvalidInputError

MAX_YAML_BYTES = 256 * 1024


def load_yaml(path: Path) -> Any:
    if path.stat().st_size > MAX_YAML_BYTES:
        raise InvalidInputError(f"{path.name} exceeds {MAX_YAML_BYTES} bytes")
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


@dataclass
class Repo:
    entities: dict[str, EntityDef] = field(default_factory=dict)
    sources: dict[str, SourceSchema] = field(default_factory=dict)
    feature_sets: dict[str, FeatureSetDef] = field(default_factory=dict)

    def source_for(self, fs: FeatureSetDef) -> SourceSchema:
        schema = self.sources.get(fs.source)
        if schema is None:
            raise InvalidInputError(f"feature set {fs.version_id} references unknown source")
        return schema


def parse_feature_set(data: Any, origin: str = "<memory>") -> FeatureSetDef:
    if not isinstance(data, dict):
        raise InvalidInputError(f"{origin}: feature set must be a mapping")
    try:
        return FeatureSetDef.model_validate(data)
    except ValueError as exc:
        raise InvalidInputError(f"{origin}: invalid feature set: {exc}") from exc


def load_repo(root: Path) -> Repo:
    if not root.is_dir():
        raise InvalidInputError("feature repo directory not found")
    repo = Repo()
    ent_file = root / "entities.yaml"
    if ent_file.is_file():
        data = load_yaml(ent_file) or {}
        for item in data.get("entities", []):
            try:
                ent = EntityDef.model_validate(item)
            except ValueError as exc:
                raise InvalidInputError(f"entities.yaml: {exc}") from exc
            repo.entities[ent.name] = ent
    for path in sorted((root / "sources").glob("*.yaml")):
        data = load_yaml(path)
        if not isinstance(data, dict):
            raise InvalidInputError(f"{path.name}: must be a mapping")
        ent_name = data.get("entity")
        if ent_name not in repo.entities:
            raise InvalidInputError(f"{path.name}: unknown entity {ent_name!r}")
        try:
            schema = SourceSchema.model_validate({**data, "entity": repo.entities[ent_name]})
        except ValueError as exc:
            raise InvalidInputError(f"{path.name}: {exc}") from exc
        repo.sources[schema.source_id] = schema
    for path in sorted((root / "feature_sets").glob("*.yaml")):
        fs = parse_feature_set(load_yaml(path), path.name)
        if fs.version_id in repo.feature_sets:
            raise InvalidInputError(f"duplicate feature set version {fs.version_id}")
        repo.feature_sets[fs.version_id] = fs
    return repo
