"""End-to-end CPU demo on synthetic data (``featureops demo run``).

Timeline (simulated, injected clock; all data synthetic):

* T0 = start + 42d + 6h: ingest daily batches known by T0, build the
  point-in-time training dataset (labels available by T0), run two leaky
  negative controls, train CPU models, package bundle B1, materialize
  generation G1 at the head snapshot's availability watermark (start + 42d,
  the last complete day), check parity, run release gates, promote B1,
  predict.
* T1 = start + 49d + 6h: ingest the next week, materialize G2 (as of
  start + 49d), predict;
  roll the online pointer back to G1 (predictions are then correctly
  rejected as stale) and forward again; train B2 on more labels, promote,
  then roll the model back to B1.

Prints real IDs, audit results, parity and metrics; writes
``results/demo/summary.json`` in the workspace.
"""

from __future__ import annotations

import datetime as dt
import json
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

from featureops.config import FeatureOpsConfig
from featureops.contracts.entities import encode_entity_key
from featureops.demo.generator import DriftConfig, ScenarioConfig, SyntheticData, generate
from featureops.errors import ConflictError, FeatureOpsError, InvalidInputError
from featureops.hashing import canonical_json
from featureops.lineage import lineage_graph
from featureops.materialize.parity import check_parity
from featureops.platform import Platform
from featureops.serving.predictor import PredictionService
from featureops.serving.release import ReleaseManager
from featureops.timeutil import FixedClock, iso
from featureops.training.dataset import build_training_dataset
from featureops.training.model import create_bundle, train_models
from featureops.training.negative_controls import label_window_features, latest_values_features

MARKER = ".featureops-demo-workspace"
FSV = "customer_activity@v1"


def default_scenario(seed: int) -> ScenarioConfig:
    return ScenarioConfig(seed=seed, days=56, drift=DriftConfig(start_day=49))


def prepare_workspace(root: Path, reset: bool) -> None:
    if root.exists() and any(root.iterdir()):
        if not (root / MARKER).exists():
            raise InvalidInputError(
                "workspace is not empty and not demo-owned; refusing to use or reset it"
            )
        if reset:
            shutil.rmtree(root)
        elif (root / "registry.db").exists():
            # the demo replays a fixed simulated timeline from day 0; continuing on top
            # of a finished run would mix timelines (wrong snapshot, older as_of)
            raise ConflictError(
                "demo workspace already holds a previous run; rerun with --reset "
                "(deletes only this demo-owned workspace)",
                details={"workspace": str(root.name)},
            )
    root.mkdir(parents=True, exist_ok=True)
    (root / MARKER).write_text("created by featureops demo run\n", encoding="utf-8")


def ingest_until(p: Platform, data: SyntheticData, until: dt.datetime) -> str | None:
    assert isinstance(p.clock, FixedClock)
    schema = p.repo().sources["customer_events"]
    head = p.snapshots.head(schema.source_id)
    for b in data.batches:
        if b.ingest_at > until or (head and b.ingest_at <= p.clock.now()):
            continue
        p.clock.set(b.ingest_at)
        head = p.snapshots.ingest(
            schema, b.table, batch_label=f"day:{iso(b.watermark)[:10]}", watermark=b.watermark
        ).snapshot_id
    p.clock.set(until)
    return head


def _metrics(run: dict[str, Any]) -> dict[str, Any]:
    t = run["test"]
    return {
        k: (round(v, 4) if isinstance(v, float) else v)
        for k, v in t.items()
        if k in ("pr_auc", "roc_auc", "brier", "f1", "precision", "recall", "prevalence", "n")
    }


def run_demo(
    cfg: FeatureOpsConfig,
    *,
    reset: bool = False,
    log: Callable[[str], None] = print,
    scenario: ScenarioConfig | None = None,
) -> dict[str, Any]:
    prepare_workspace(cfg.root, reset)
    sc = scenario or default_scenario(cfg.seed)
    data = generate(sc)
    clock = FixedClock(sc.start_dt)
    p = Platform(cfg, clock)
    threads = cfg.limits.cpu_threads
    summary: dict[str, Any] = {
        "synthetic_data": True,
        "scenario": sc.to_dict(),
        "generator_stats": data.stats,
    }
    log(
        f"[data] synthetic events={data.stats['events_total']} "
        f"observations={data.stats['observations']} "
        f"label_prevalence={data.stats['label_prevalence']:.3f} (seed={sc.seed})"
    )

    repo = p.repo()
    fs = repo.feature_sets[FSV]
    schema = repo.source_for(fs)
    reg = p.features.register(fs, schema)
    log(
        f"[registry] {reg.version_id} fingerprint={reg.fingerprint[:16]} "
        f"features={len(fs.features)}"
    )

    t0 = sc.start_dt + dt.timedelta(days=42, hours=6)
    snap0 = ingest_until(p, data, t0)
    assert snap0 is not None
    snap_obj = p.snapshots.get_snapshot(snap0)
    log(
        f"[ingest] head={snap0} rows={snap_obj.row_count} "
        f"segments={len(snap_obj.manifest['segments'])} "
        f"watermark={iso(snap_obj.watermark)} late_rows={snap_obj.manifest.get('late_rows', 0)}"
    )
    summary["snapshot_t0"] = snap0

    ds = build_training_dataset(
        p.ws, p.registry, p.retriever, data.observations, reg, snap0, t0, seed=sc.seed
    )
    audit = ds.manifest["audit"]
    log(
        f"[dataset] {ds.dataset_id} rows={ds.manifest['rows']} "
        f"excluded_label_unavailable={ds.manifest['excluded_label_unavailable']} "
        f"embargoed={ds.manifest['embargoed_rows']} leakage_audit="
        f"{'PASS' if audit['passed'] else 'FAIL'} oracle_recheck="
        f"{audit['oracle_recheck']['checked_rows']}rows/{audit['oracle_recheck']['mismatches']}"
        " mismatches"
    )
    summary["dataset"] = {
        "id": ds.dataset_id,
        "rows": ds.manifest["rows"],
        "splits": ds.manifest["splits"],
        "audit": audit,
    }

    spine = data.observations.drop_columns(["label", "label_available_at"])
    controls = {}
    for name, feats in (
        ("latest_values_join", latest_values_features(p.retriever, spine, reg, snap0, t0)),
        (
            "label_window_join",
            label_window_features(p.retriever, spine, reg, snap0, dt.timedelta(hours=24)),
        ),
    ):
        leaky = build_training_dataset(
            p.ws,
            p.registry,
            p.retriever,
            data.observations,
            reg,
            snap0,
            t0,
            seed=sc.seed,
            kind=f"negative_control_{name}",
            features_override=feats,
        )
        lrun = train_models(
            p.ws, p.registry, leaky, seed=sc.seed, allow_failed_audit=True, threads=threads
        )
        prov = leaky.manifest["audit"]["provenance"]["feature_sets"][fs.name]
        controls[name] = {
            "dataset_id": leaky.dataset_id,
            "audit_passed": leaky.manifest["audit"]["passed"],
            "rows_with_future_events": prov["rows_with_future_events"],
            "rows_with_unavailable_events": prov["rows_with_unavailable_events"],
            "oracle_mismatches": leaky.manifest["audit"]["oracle_recheck"]["mismatches"],
            "test_metrics_NOT_VALID": _metrics(lrun.manifest),
        }
        verdict = "PASS" if controls[name]["audit_passed"] else "FAIL"
        leaky_pr = controls[name]["test_metrics_NOT_VALID"]["pr_auc"]
        log(
            f"[negative-control] {name}: audit={verdict} "
            f"future_rows={prov['rows_with_future_events']} "
            f"test_pr_auc(leaky, invalid)={leaky_pr}"
        )
    summary["negative_controls"] = controls

    run1 = train_models(p.ws, p.registry, ds, seed=sc.seed, threads=threads)
    r1 = run1.manifest
    val_best = r1["candidates_validation"][r1["selected_model"]]["validation"]["pr_auc"]
    val_dummy = r1["candidates_validation"]["dummy_prior"]["validation"]["pr_auc"]
    log(
        f"[train] {run1.run_id} selected={r1['selected_model']} val_pr_auc={val_best:.4f} "
        f"dummy_val_pr_auc={val_dummy:.4f} test={_metrics(r1)}"
    )
    b1 = create_bundle(p.ws, p.registry, run1.run_id)
    summary["model_b1"] = {
        "run_id": run1.run_id,
        "bundle_id": b1["bundle_id"],
        "selected": r1["selected_model"],
        "test": _metrics(r1),
        "test_baseline": _metrics({"test": r1["test_baseline_dummy"]}),
        "candidates_validation_pr_auc": {
            k: round(v["validation"]["pr_auc"] or 0, 4)
            for k, v in r1["candidates_validation"].items()
        },
    }

    g1 = p.materializer.materialize(FSV)  # as_of = availability watermark of the head
    log(f"[materialize] {g1.generation_id} as_of={g1.as_of} rows={g1.rows} status={g1.status}")
    entity = schema.entity
    gen1 = p.online.get_generation(g1.generation_id)
    rm = ReleaseManager(p)
    keys = rm._sample_keys(g1.generation_id, 10_000)
    parity = check_parity(
        p.retriever,
        p.online,
        reg,
        entity,
        [*keys, encode_entity_key(entity, ["c_never_seen"])],
        gen1,
    )
    log(
        f"[parity] entities={parity.compared_entities} values={parity.compared_values} "
        f"mismatches={parity.mismatches} -> {'PASS' if parity.passed else 'FAIL'}"
    )
    summary["generation_g1"] = g1.to_dict()
    summary["parity_g1"] = {k: v for k, v in parity.to_dict().items() if k != "examples"}

    gates = rm.validate(b1["bundle_id"])
    log("[gates] " + ", ".join(f"{g.name}={'ok' if g.passed else 'FAIL'}" for g in gates.gates))
    summary["gates_b1"] = gates.to_dict()
    if not gates.passed:
        raise FeatureOpsError("release gates failed for B1; see summary")
    dep = rm.promote(b1["bundle_id"], reason="demo initial release")
    log(f"[promote] active={dep['bundle_id']} seq={dep['seq']}")

    svc = PredictionService(p)
    clock.set(t0 + dt.timedelta(hours=1))
    sample = [["c00001"], ["c00042"], ["c00137"], ["c_never_seen"]]
    resp = svc.predict(sample)
    log(
        f"[predict] generation={resp.generation_id} age_h={resp.feature_age_seconds / 3600:.1f} "
        + " ".join(
            f"{pr.entity_key}:{pr.probability:.3f}{'*' if pr.reason_codes else ''}"
            for pr in resp.predictions
        )
    )
    summary["predictions_t0"] = resp.to_dict()

    # ---- week 2: new data, new generation, rollback drills
    t1 = sc.start_dt + dt.timedelta(days=49, hours=6)
    snap1 = ingest_until(p, data, t1)
    assert snap1 is not None
    g2 = p.materializer.materialize(FSV)
    clock.set(t1 + dt.timedelta(hours=1))
    resp2 = svc.predict(sample[:2])
    log(
        f"[materialize] {g2.generation_id} as_of={g2.as_of}; predictions now use "
        f"{resp2.generation_id}"
    )
    p.materializer.rollback(FSV, g1.generation_id, reason="demo drill")
    try:
        svc.predict(sample[:1])
        stale_outcome = "served"
    except FeatureOpsError as exc:
        stale_outcome = exc.code
    p.materializer.rollback(FSV, g2.generation_id, reason="demo drill: restore")
    log(f"[online-rollback] to G1 -> predict {stale_outcome} (G1 older than TTL); restored G2")
    summary["generation_g2"] = g2.to_dict()
    summary["online_rollback_drill"] = {
        "prediction_after_rollback_to_g1": stale_outcome,
        "switch_log": p.online.switch_log(FSV),
    }

    ds2 = build_training_dataset(
        p.ws, p.registry, p.retriever, data.observations, reg, snap1, t1, seed=sc.seed
    )
    run2 = train_models(p.ws, p.registry, ds2, seed=sc.seed, threads=threads)
    b2 = create_bundle(p.ws, p.registry, run2.run_id)
    gates2 = rm.validate(b2["bundle_id"])
    rm.promote(b2["bundle_id"], reason="demo retrain with one more week of labels")
    after_promote = svc.predict(sample[:1]).bundle_id
    rb = rm.rollback(reason="demo model rollback drill")
    after_rollback = svc.predict(sample[:1]).bundle_id
    log(
        f"[model] B2={b2['bundle_id']} gates={'PASS' if gates2.passed else 'FAIL'} promoted "
        f"(served={after_promote}); rollback -> active={rb['bundle_id']} "
        f"(served={after_rollback})"
    )
    summary["model_b2"] = {
        "bundle_id": b2["bundle_id"],
        "dataset_id": ds2.dataset_id,
        "test": _metrics(run2.manifest),
        "gates_passed": gates2.passed,
    }
    summary["model_rollback"] = {
        "active_after_rollback": rb["bundle_id"],
        "served_after_promote": after_promote,
        "served_after_rollback": after_rollback,
    }
    lin = lineage_graph(p, b1["bundle_id"])
    summary["lineage_b1"] = lin
    log(
        f"[lineage] {b1['bundle_id']}: {len(lin['nodes'])} nodes, {len(lin['edges'])} edges, "
        f"problems={len(lin['problems'])}"
    )

    # ---- week 3 (drift starts on day 49): refresh pipeline with monitoring
    summary["monitoring"] = _monitoring_stage(p, data, sc, ds.dataset_id, g1, t0, log)
    # The demo runs on a simulated clock; serving at real "now" would see stale
    # features, and serving before the last generation's as_of is time travel.
    summary["serve_clock_at"] = iso(p.clock.now())

    out = p.ws.results_dir / "demo"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(
        json.dumps(json.loads(canonical_json(summary)), indent=2), encoding="utf-8"
    )
    log(f"[done] summary -> {p.ws.rel(out / 'summary.json')} (workspace-relative)")
    log(f"[serve] uv run featureops serve --clock-at {summary['serve_clock_at']}")
    summary["_platform"] = p
    return summary


def _monitoring_stage(
    p: Platform,
    data: SyntheticData,
    sc: ScenarioConfig,
    dataset_id: str,
    g1: Any,
    t0: dt.datetime,
    log: Callable[[str], None],
) -> dict[str, Any]:
    from featureops.monitoring.monitor import build_reference, run_monitor
    from featureops.pipelines.definitions import build_refresh, refresh_params
    from featureops.pipelines.runner import PipelineRunner

    assert isinstance(p.clock, FixedClock)
    train_ref = build_reference(p, dataset_id, split="train")
    ref = build_reference(p, dataset_id, split="test")
    log(
        f"[monitor-reference] train split: {train_ref['warmup']['truncated_fraction']:.0%} of "
        "rows have truncated 30-day windows (warm-up) -> would read as drift; using test split "
        f"{ref['reference_id']} ({ref['rows']} rows, truncated "
        f"{ref['warmup']['truncated_fraction']:.0%})"
    )
    control = run_monitor(
        p, ref["reference_id"], generation_id=g1.generation_id, now=t0 + dt.timedelta(hours=1)
    )
    log(f"[monitor] control G1 (pre-drift) status={control.status} alerts={len(control.alerts())}")
    t2 = sc.start_dt + dt.timedelta(days=sc.days, hours=6)
    ingest_until(p, data, t2)
    p.clock.set(t2 + dt.timedelta(hours=1))
    run = PipelineRunner(p).run(
        build_refresh(refresh_params(p, FSV, reference_id=ref["reference_id"]))
    )
    if run.status != "succeeded":
        failed: dict[str, object] = {t.task: t.error for t in run.tasks if t.status != "succeeded"}
        raise FeatureOpsError(f"refresh pipeline {run.run_id} failed", details=failed)
    mon = run.output("monitor")
    gen3 = run.output("materialize")
    log(
        f"[pipeline] refresh {run.run_id} status={run.status} -> {gen3['generation_id']} "
        f"as_of={gen3['as_of']}; monitor status={mon['status']} alerts={mon['alerts']}"
    )
    return {
        "reference_id": ref["reference_id"],
        "train_split_warmup_truncated_fraction": train_ref["warmup"]["truncated_fraction"],
        "control_g1": {
            "report_id": control.report_id,
            "status": control.status,
            "alerts": [f"{c.category}/{c.name}/{c.feature or '-'}" for c in control.alerts()],
        },
        "refresh_run": {"run_id": run.run_id, "status": run.status},
        "generation_g3": gen3,
        "drift_report": mon,
    }
