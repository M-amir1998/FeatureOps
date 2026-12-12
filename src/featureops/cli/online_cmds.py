"""``featureops materialize`` and ``featureops online ...`` commands."""

from __future__ import annotations

from pathlib import Path

import typer

from featureops.cli.main import ConfigOpt, JsonOpt, app, emit, platform_from
from featureops.contracts.entities import encode_entity_key
from featureops.locking import WriterLock
from featureops.timeutil import parse_utc

online_app = typer.Typer(help="Online feature store: read, generations, rollback, retention.")
app.add_typer(online_app, name="online")


@app.command("materialize")
def materialize(
    feature_set: str = typer.Option(..., "--feature-set"),
    as_of: str | None = typer.Option(
        None,
        "--as-of",
        help="ISO-8601 UTC; default and maximum: the snapshot's availability watermark.",
    ),
    snapshot: str | None = typer.Option(None, "--snapshot", help="Default: source head."),
    config: Path | None = ConfigOpt,
    as_json: bool = JsonOpt,
) -> None:
    """Compute and atomically publish an online generation at ``as_of``."""
    p = platform_from(config)
    rep = p.materializer.materialize(
        feature_set, parse_utc(as_of, field="as_of") if as_of else None, snapshot
    )
    emit(
        rep.to_dict(),
        as_json,
        f"{rep.status}: {rep.generation_id} rows={rep.rows} "
        f"snapshot={rep.snapshot_id} as_of={rep.as_of}",
    )


@online_app.command("get")
def online_get(
    keys: list[str] = typer.Argument(..., help="Entity key values (single-key entities)."),
    feature_set: str = typer.Option(..., "--feature-set"),
    generation: str | None = typer.Option(None, "--generation"),
    config: Path | None = ConfigOpt,
) -> None:
    """Read features for entity keys from the current (or a pinned) generation."""
    p = platform_from(config)
    fs = p.features.get(feature_set).definition
    entity = p.snapshots.get_schema(fs.source, fs.source_schema_version).entity
    encoded = [encode_entity_key(entity, [k]) for k in keys]
    res = p.online.get_features(
        encoded, feature_set, generation, max_keys=p.cfg.limits.online_read_max_keys
    )
    emit(
        {
            "generation_id": res.generation.generation_id,
            "as_of": res.generation.as_of,
            "records": [
                {
                    "entity_key": r.entity_key,
                    "status": r.status,
                    "values": r.values,
                    "latest_event_time": r.latest_event_time,
                }
                for r in res.records
            ],
        },
        True,
    )


@online_app.command("generations")
def online_generations(
    feature_set: str, config: Path | None = ConfigOpt, as_json: bool = JsonOpt
) -> None:
    """List generations and the switch log of a feature set version."""
    p = platform_from(config)
    cur = p.online.current(feature_set)
    gens = [
        {
            "generation_id": g.generation_id,
            "as_of": g.as_of,
            "status": g.status,
            "rows": g.row_count,
            "current": cur is not None and g.generation_id == cur.generation_id,
            "snapshot_id": g.manifest.get("snapshot_id"),
        }
        for g in p.online.list_generations(feature_set)
    ]
    lines = [
        f"{'*' if g['current'] else ' '} {g['generation_id']} {g['status']:9} "
        f"as_of={g['as_of']} rows={g['rows']}"
        for g in gens
    ]
    emit(
        {"generations": gens, "switch_log": p.online.switch_log(feature_set)},
        as_json,
        "\n".join(lines) or "(none)",
    )


@online_app.command("rollback")
def online_rollback(
    feature_set: str,
    to_generation: str = typer.Option(..., "--to"),
    reason: str = typer.Option("", "--reason"),
    config: Path | None = ConfigOpt,
) -> None:
    """Switch the online pointer to a retained, complete, published generation."""
    p = platform_from(config)
    p.materializer.rollback(feature_set, to_generation, reason)
    emit({"feature_set": feature_set, "current": to_generation}, True)


@online_app.command("prune")
def online_prune(
    feature_set: str,
    keep: int = typer.Option(2, "--keep", min=1),
    apply: bool = typer.Option(False, "--apply", help="Delete (default: dry run)."),
    config: Path | None = ConfigOpt,
) -> None:
    """Retire old generations (never the current/previous or deployment-pinned ones)."""
    p = platform_from(config)
    with WriterLock(p.ws.lock_path):
        victims = p.online.prune(feature_set, keep=keep, dry_run=not apply)
    emit({"dry_run": not apply, "retired": victims}, True)


@online_app.command("reconcile")
def online_reconcile(feature_set: str, config: Path | None = ConfigOpt) -> None:
    """Align registry generation status with the online store after an interruption.

    Marks generations the online store already published as published in the
    registry (audited as ``materialize.publish_recovered``) and lists
    abandoned staging generations (never served; ``prune --apply`` removes them).
    """
    p = platform_from(config)
    with WriterLock(p.ws.lock_path):
        res = p.materializer.reconcile(feature_set)
    emit(res, True)
