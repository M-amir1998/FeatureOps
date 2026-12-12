"""``featureops registry ...`` and ``featureops snapshots ...`` commands."""

from __future__ import annotations

from pathlib import Path

import pyarrow.parquet as pq
import typer

from featureops.cli.main import ConfigOpt, JsonOpt, app, emit, platform_from
from featureops.contracts.features import validate_against_source
from featureops.contracts.repo import load_yaml, parse_feature_set
from featureops.errors import InvalidInputError

registry_app = typer.Typer(help="Feature set definitions: validate, register, inspect.")
snapshots_app = typer.Typer(help="Immutable source snapshots.")
app.add_typer(registry_app, name="registry")
app.add_typer(snapshots_app, name="snapshots")


@registry_app.command("validate")
def registry_validate(config: Path | None = ConfigOpt, as_json: bool = JsonOpt) -> None:
    """Validate every feature set in the feature repo against its source schema."""
    p = platform_from(config)
    repo = p.repo()
    report = {}
    for vid, fs in sorted(repo.feature_sets.items()):
        report[vid] = validate_against_source(fs, repo.source_for(fs))
    lines = [f"{vid}: {'OK' if not probs else '; '.join(probs)}" for vid, probs in report.items()]
    emit({"feature_sets": report}, as_json, "\n".join(lines))
    if any(report.values()):
        raise typer.Exit(code=2)


@registry_app.command("register")
def registry_register(
    version_id: str | None = typer.Argument(None, help="e.g. customer_activity@v1 (default: all)"),
    file: Path | None = typer.Option(None, "--file", help="Register a feature set YAML file."),
    allow_breaking: bool = typer.Option(False, "--allow-breaking"),
    config: Path | None = ConfigOpt,
    as_json: bool = JsonOpt,
) -> None:
    """Register feature set versions (idempotent; immutable once published)."""
    p = platform_from(config)
    repo = p.repo()
    if file is not None:
        fs_list = [parse_feature_set(load_yaml(file), file.name)]
    elif version_id is not None:
        if version_id not in repo.feature_sets:
            raise InvalidInputError(f"{version_id} not found in feature repo")
        fs_list = [repo.feature_sets[version_id]]
    else:
        fs_list = sorted(repo.feature_sets.values(), key=lambda f: (f.name, f.version))
    out = []
    for fs in fs_list:
        r = p.features.register(fs, repo.source_for(fs), allow_breaking=allow_breaking)
        out.append(
            {
                "version_id": r.version_id,
                "fingerprint": r.fingerprint,
                "created": r.created,
                "compatibility": r.compatibility,
            }
        )
    lines = [
        f"{o['version_id']}  {str(o['fingerprint'])[:16]}  "
        f"{'registered' if o['created'] else 'unchanged'} ({o['compatibility']})"
        for o in out
    ]
    emit({"registered": out}, as_json, "\n".join(lines))


@registry_app.command("list")
def registry_list(config: Path | None = ConfigOpt, as_json: bool = JsonOpt) -> None:
    """List registered feature set versions."""
    p = platform_from(config)
    rows = [
        {
            "version_id": r.version_id,
            "fingerprint": r.fingerprint,
            "features": len(r.definition.features),
            "compatibility": r.compatibility,
        }
        for r in p.features.list()
    ]
    lines = [
        f"{r['version_id']:28} {str(r['fingerprint'])[:16]}  {r['features']:3} features  "
        f"{r['compatibility']}"
        for r in rows
    ]
    emit({"feature_sets": rows}, as_json, "\n".join(lines) or "(none registered)")


@registry_app.command("describe")
def registry_describe(version_id: str, config: Path | None = ConfigOpt) -> None:
    """Show the catalog entry of one feature set version (JSON)."""
    emit(platform_from(config).features.describe(version_id), True)


@registry_app.command("diff")
def registry_diff(a: str, b: str, config: Path | None = ConfigOpt) -> None:
    """Show feature-level differences and compatibility class between two versions."""
    emit(platform_from(config).features.diff(a, b), True)


@snapshots_app.command("ingest")
def snapshots_ingest(
    file: Path = typer.Argument(..., help="Parquet file with raw events."),
    source: str = typer.Option(..., "--source"),
    config: Path | None = ConfigOpt,
    as_json: bool = JsonOpt,
) -> None:
    """Validate and ingest a Parquet batch into a new immutable snapshot."""
    p = platform_from(config)
    schema = p.repo().sources.get(source)
    if schema is None:
        raise InvalidInputError(f"unknown source {source}")
    if not file.is_file() or file.suffix != ".parquet":
        raise InvalidInputError("input must be an existing .parquet file")
    report = p.snapshots.ingest(schema, pq.read_table(file), batch_label=file.name)
    d = report.to_dict()
    emit(
        d,
        as_json,
        f"{report.status}: snapshot={report.snapshot_id} new={report.new_rows} "
        f"identical={report.identical_existing} rejected={report.rejected}",
    )


@snapshots_app.command("list")
def snapshots_list(source: str, config: Path | None = ConfigOpt, as_json: bool = JsonOpt) -> None:
    """List snapshots of a source (head marked with *)."""
    p = platform_from(config)
    head = p.snapshots.head(source)
    rows = [
        {
            "snapshot_id": s.snapshot_id,
            "rows": s.row_count,
            "head": s.snapshot_id == head,
            "parent": s.manifest.get("parent_snapshot_id"),
            "max_available_at": s.manifest.get("max_available_at"),
        }
        for s in p.snapshots.list_snapshots(source)
    ]
    lines = [
        f"{'*' if r['head'] else ' '} {r['snapshot_id']}  rows={r['rows']}  "
        f"max_available_at={r['max_available_at']}"
        for r in rows
    ]
    emit({"snapshots": rows}, as_json, "\n".join(lines) or "(no snapshots)")


@snapshots_app.command("verify")
def snapshots_verify(snapshot_id: str, config: Path | None = ConfigOpt) -> None:
    """Re-hash snapshot files against the manifest."""
    problems = platform_from(config).snapshots.verify(snapshot_id)
    emit({"snapshot_id": snapshot_id, "ok": not problems, "problems": problems}, True)
    if problems:
        raise typer.Exit(code=8)


@snapshots_app.command("reconcile")
def snapshots_reconcile(
    apply: bool = typer.Option(False, "--apply", help="Delete orphans (default: dry run)."),
    config: Path | None = ConfigOpt,
) -> None:
    """Find unreferenced staging dirs / orphan segments from interrupted runs."""
    res = platform_from(config).snapshots.reconcile(dry_run=not apply)
    emit({"dry_run": not apply, **res}, True)


historical_app = typer.Typer(help="Point-in-time historical feature retrieval.")
app.add_typer(historical_app, name="historical")


@historical_app.command("build")
def historical_build(
    observations: Path = typer.Option(..., "--observations", help="Observation Parquet file."),
    feature_set: str = typer.Option(..., "--feature-set", help="e.g. customer_activity@v1"),
    snapshot: str | None = typer.Option(None, "--snapshot", help="Default: source head."),
    mode: str = typer.Option("as_known", "--mode", help="as_known | as_revised"),
    config: Path | None = ConfigOpt,
    as_json: bool = JsonOpt,
) -> None:
    """Compute point-in-time features for observations; writes Parquet + lineage."""
    import json as _json

    from featureops.hashing import canonical_json
    from featureops.offline.audit import audit_point_in_time
    from featureops.offline.historical import CutoffPolicy, HistoricalRetriever

    if mode not in ("as_known", "as_revised"):
        raise InvalidInputError("mode must be as_known or as_revised")
    if not observations.is_file() or observations.suffix != ".parquet":
        raise InvalidInputError("observations must be an existing .parquet file")
    p = platform_from(config)
    reg = p.features.get(feature_set)
    src = reg.definition.source
    snap = snapshot or p.snapshots.head(src)
    if snap is None:
        raise InvalidInputError(f"source {src} has no snapshot")
    obs = pq.read_table(observations)
    keep = [c for c in obs.column_names if c != "label" and c != "label_available_at"]
    retriever = HistoricalRetriever(p.snapshots, p.cfg.duckdb, p.cfg.limits)
    res = retriever.get_historical_features(
        obs.select(keep),
        reg,
        {src: snap},
        CutoffPolicy(mode=mode),  # type: ignore[arg-type]
    )
    audit = audit_point_in_time(res.table, [reg.definition.name])
    out_dir = p.ws.datasets_dir / "historical" / str(res.lineage["lineage_id"])
    out_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(res.table, out_dir / "features.parquet")
    manifest = {**res.lineage, "audit": audit, "path": p.ws.rel(out_dir / "features.parquet")}
    (out_dir / "manifest.json").write_text(
        _json.dumps(_json.loads(canonical_json(manifest)), indent=2), encoding="utf-8"
    )
    emit(
        manifest,
        as_json,
        f"{res.lineage['lineage_id']}: rows={res.table.num_rows} "
        f"audit={'PASS' if audit['passed'] else 'FAIL'} -> {manifest['path']}",
    )
