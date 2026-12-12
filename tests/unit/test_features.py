from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import pytest

from featureops.contracts.features import FeatureSetDef, validate_against_source
from featureops.contracts.repo import load_repo, load_yaml, parse_feature_set
from featureops.demo.generator import source_schema
from featureops.errors import ConflictError, IncompatibleError, InvalidInputError
from featureops.registry.features import FeatureRegistry
from featureops.registry.store import Registry

REPO = Path(__file__).resolve().parents[2]


def _repo_fs() -> tuple[FeatureSetDef, Any]:
    repo = load_repo(REPO / "feature_repo")
    fs = repo.feature_sets["customer_activity@v1"]
    return fs, repo.source_for(fs)


def _with(fs: FeatureSetDef, **changes: Any) -> dict[str, Any]:
    d = fs.model_dump(mode="json")
    d.update(changes)
    return d


def _feature(name: str, **kw: Any) -> dict[str, Any]:
    return {"name": name, "transform": "count", "window": "7d", "dtype": "int64", **kw}


def test_repo_loads_and_matches_generator_schema() -> None:
    fs, schema = _repo_fs()
    assert schema == source_schema()
    assert validate_against_source(fs, schema) == []
    assert fs.topological_order().index("cart_to_view_ratio_7d") > fs.topological_order().index(
        "view_count_7d"
    )


@pytest.mark.parametrize(
    ("feature", "needle"),
    [
        (_feature("x", transform="sum", field="nope", dtype="float64"), "unknown source field"),
        (_feature("x", transform="sum", field="channel", dtype="string"), "numeric field"),
        (
            _feature("x", filters=[{"field": "event_type", "op": "eq", "value": "purchse"}]),
            "declared category",
        ),
        (_feature("x", dtype="float64"), "produces int64"),
        (
            _feature(
                "x",
                transform="mean",
                field="amount",
                dtype="float64",
                missing={"policy": "default", "value": "zero"},
            ),
            "default value",
        ),
        (_feature("amount"), "collides"),
    ],
)
def test_invalid_features_against_source(feature: dict[str, Any], needle: str) -> None:
    fs, schema = _repo_fs()
    bad = parse_feature_set(_with(fs, features=[feature]))
    problems = validate_against_source(bad, schema)
    assert any(needle in p for p in problems), problems


@pytest.mark.parametrize(
    "features",
    [
        [_feature("a"), _feature("a")],
        [{"name": "r", "transform": "ratio", "inputs": ["a", "b"], "dtype": "float64"}],
        [
            {"name": "r1", "transform": "ratio", "inputs": ["r2", "r2"], "dtype": "float64"},
            {"name": "r2", "transform": "ratio", "inputs": ["r1", "r1"], "dtype": "float64"},
        ],
        [{"name": "x", "transform": "count", "dtype": "int64"}],
        [_feature("_hidden")],
        [_feature("x", window="7weeks")],
        [_feature("x", transform="latest", dtype="string")],
    ],
)
def test_structurally_invalid_feature_sets(features: list[dict[str, Any]]) -> None:
    fs, _ = _repo_fs()
    with pytest.raises(InvalidInputError):
        parse_feature_set(_with(fs, features=features))


def test_fingerprint_tracks_semantics_not_descriptions() -> None:
    fs, schema = _repo_fs()
    fp = fs.fingerprint(schema.fingerprint())
    feats = fs.model_dump(mode="json")["features"]
    feats[0]["description"] = "changed text"
    assert parse_feature_set(_with(fs, features=feats)).fingerprint(schema.fingerprint()) == fp
    feats[0]["window"] = "8d"
    assert parse_feature_set(_with(fs, features=feats)).fingerprint(schema.fingerprint()) != fp
    assert (
        parse_feature_set(_with(fs, window_upper="exclusive")).fingerprint(schema.fingerprint())
        != fp
    )


def test_registry_versions_compatibility_and_restart(tmp_path: Path) -> None:
    fs, schema = _repo_fs()
    reg = FeatureRegistry(Registry(tmp_path / "r.db"))
    r1 = reg.register(fs, schema)
    assert r1.created and r1.compatibility == "initial"
    assert not reg.register(fs, schema).created  # idempotent
    changed = parse_feature_set(_with(fs, ttl="12h"))
    with pytest.raises(ConflictError):
        reg.register(changed, schema)
    v2 = parse_feature_set(load_yaml(REPO / "examples" / "customer_activity_v2.yaml"))
    r2 = reg.register(v2, schema)
    assert r2.compatibility == "additive"
    assert reg.diff("customer_activity@v1", "customer_activity@v2")["changes"] == [
        {"feature": "purchase_count_24h", "change": "added"}
    ]
    v3 = parse_feature_set(
        _with(fs, version=3, features=fs.model_dump(mode="json")["features"][:3])
    )
    with pytest.raises(IncompatibleError):
        reg.register(v3, schema)
    assert reg.register(v3, schema, allow_breaking=True).compatibility == "breaking"
    reopened = FeatureRegistry(Registry(tmp_path / "r.db"))
    assert [r.version_id for r in reopened.list("customer_activity")] == [
        "customer_activity@v1",
        "customer_activity@v2",
        "customer_activity@v3",
    ]
    assert reopened.describe("customer_activity@v1")["fingerprint"] == r1.fingerprint


def test_concurrent_duplicate_registration(tmp_path: Path) -> None:
    fs, schema = _repo_fs()
    path = tmp_path / "r.db"
    Registry(path)
    created: list[bool] = []
    errors: list[BaseException] = []

    def work() -> None:
        try:
            created.append(FeatureRegistry(Registry(path)).register(fs, schema).created)
        except BaseException as exc:  # pragma: no cover - surfaced below
            errors.append(exc)

    threads = [threading.Thread(target=work) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert sorted(created) == [False] * 5 + [True]
