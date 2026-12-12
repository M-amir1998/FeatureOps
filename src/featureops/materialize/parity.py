"""Train/serve parity: offline historical values vs materialized online values.

For the same entity, prediction time (= generation as_of), knowledge cutoff,
source snapshot and feature set version, the online generation must equal
the offline historical retrieval - including empty-history/default values,
feature names, order and dtypes. Online reads that are stale relative to a
request time are reported as stale, never compared to fresher offline data.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import pyarrow as pa

from featureops.contracts.entities import EntityDef, decode_entity_key
from featureops.contracts.schema import TS_TYPE
from featureops.offline.historical import CutoffPolicy, HistoricalRetriever
from featureops.offline.oracle import values_equal
from featureops.online.store import GenerationInfo, SQLiteOnlineStore
from featureops.registry.features import RegisteredFeatureSet
from featureops.timeutil import parse_utc

MAX_REPORTED = 25


@dataclass
class ParityReport:
    generation_id: str
    feature_set_version: str
    compared_entities: int
    compared_values: int
    mismatches: int
    schema_ok: bool
    passed: bool
    examples: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def check_parity(
    retriever: HistoricalRetriever,
    online: SQLiteOnlineStore,
    reg: RegisteredFeatureSet,
    entity: EntityDef,
    entity_keys: Sequence[str],
    generation: GenerationInfo | None = None,
) -> ParityReport:
    fs = reg.definition
    gen = generation or online.current(reg.version_id)
    if gen is None:
        raise ValueError(f"no generation for {reg.version_id}")
    schema_ok = (
        gen.fingerprint == reg.fingerprint
        and gen.feature_names == list(fs.feature_names)
        and gen.dtypes == [f.dtype for f in fs.features]
    )
    as_of = parse_utc(gen.as_of)
    decoded = [decode_entity_key(entity, k) for k in entity_keys]
    obs = pa.table(
        {
            "observation_id": pa.array(list(entity_keys), pa.string()),
            **{kf.name: pa.array([d[i] for d in decoded]) for i, kf in enumerate(entity.keys)},
            "prediction_time": pa.array([as_of] * len(decoded), TS_TYPE),
            "cutoff_time": pa.array([as_of] * len(decoded), TS_TYPE),
        }
    )
    offline = retriever.get_historical_features(
        obs,
        reg,
        {fs.source: str(gen.manifest["snapshot_id"])},
        CutoffPolicy("as_known"),
        include_provenance=False,
    ).table.to_pylist()
    read = online.get_features(
        list(entity_keys), reg.version_id, gen.generation_id, max_keys=max(1000, len(entity_keys))
    )
    empty = dict(zip(gen.feature_names, gen.manifest["empty_history_values"], strict=True))
    mismatches, compared = 0, 0
    examples: list[dict[str, Any]] = []
    for off, rec in zip(offline, read.records, strict=True):
        on_values = rec.values if rec.status == "ok" else empty
        assert on_values is not None
        for name in fs.feature_names:
            compared += 1
            if not values_equal(off[name], on_values.get(name)):
                mismatches += 1
                if len(examples) < MAX_REPORTED:
                    examples.append(
                        {
                            "entity_key": rec.entity_key,
                            "feature": name,
                            "offline": off[name],
                            "online": on_values.get(name),
                            "online_status": rec.status,
                        }
                    )
    return ParityReport(
        gen.generation_id,
        reg.version_id,
        len(entity_keys),
        compared,
        mismatches,
        schema_ok,
        schema_ok and mismatches == 0,
        examples,
    )


def sample_generation_keys(
    online: SQLiteOnlineStore, generation_id: str, n: int, seed: int = 0
) -> list[str]:
    """Deterministic sample of up to ``n`` entity keys stored in a generation."""
    import random
    import sqlite3

    conn = sqlite3.connect(online.path)
    try:
        keys = [
            r[0]
            for r in conn.execute(
                "SELECT entity_key FROM feature_rows WHERE generation_id=? ORDER BY entity_key",
                (generation_id,),
            )
        ]
    finally:
        conn.close()
    return sorted(random.Random(seed).sample(keys, min(n, len(keys))))
