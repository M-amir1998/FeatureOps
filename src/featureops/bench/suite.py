"""Benchmark suite: deterministic synthetic workloads through the real code paths.

One profile runs in its own process (so its peak memory is its own), in a
throwaway workspace that is deleted afterwards. Studies (see
``docs/benchmarks.md``):

* ``offline``: ingest, then point-in-time retrieval for every observation,
  repeated; plus an observation-batch-size study (each batch re-reads the
  snapshot files for revision visibility) and observation-count scaling;
* ``point_in_time`` (small profiles only): SQL vs the independent Python
  oracle, plus a deliberately leaky latest-values join audited for future
  events;
* ``materialization``: initial publish, replay, parity on a key sample, and
  an interrupted write (test failpoint ``materialize.mid_write``) followed by
  a timed retry;
* ``online_lookup``: in-process single-key and 100-key reads;
* ``ml_lifecycle``: dataset build, training, bundling, release gates,
  promotion, with test metrics against the dummy baseline;
* ``prediction``: in-process single and batch predictions;
* ``http``: real HTTP over loopback (127.0.0.1) against uvicorn, at several
  client concurrencies, for feature retrieval and prediction.

All data is synthetic. Timings use ``time.perf_counter``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import http.client
import json
import os
import random
import shutil
import statistics
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from featureops.config import FeatureOpsConfig, load_config
from featureops.demo.generator import ScenarioConfig, generate
from featureops.failpoints import ENV as FAILPOINT_ENV
from featureops.failpoints import SimulatedCrash
from featureops.offline.audit import audit_point_in_time
from featureops.offline.historical import CutoffPolicy, HistoricalRetriever
from featureops.offline.oracle import oracle_features, values_equal
from featureops.platform import Platform
from featureops.timeutil import FixedClock, iso

FSV = "customer_activity@v1"
PROFILES: dict[str, dict[str, int]] = {
    "tiny": {"n_customers": 200, "days": 30},  # test smoke only
    "small": {"n_customers": 300, "days": 56},
    "medium": {"n_customers": 1500, "days": 56},
    "large": {"n_customers": 7700, "days": 56},
}
ORACLE_PROFILES = ("tiny", "small")

T = TypeVar("T")


@dataclass
class BenchConfig:
    profile: str
    repeats: int = 3
    http: bool = True
    oracle_sample: int = 300
    lookup_samples: int = 1000
    http_requests: int = 300
    concurrency: tuple[int, ...] = (1, 4, 8)
    small_batch: int = 2000
    seed: int = 20261212
    extra: dict[str, Any] = field(default_factory=dict)


def timed(fn: Callable[[], T]) -> tuple[T, float]:
    start = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - start


def summarize(seconds: list[float]) -> dict[str, Any]:
    """Latency summary in milliseconds (numpy linear-interpolated percentiles)."""
    ms = np.asarray(seconds, dtype=np.float64) * 1000.0
    p50, p95, p99 = np.percentile(ms, [50, 95, 99])
    return {
        "n": int(ms.size),
        "p50_ms": round(float(p50), 3),
        "p95_ms": round(float(p95), 3),
        "p99_ms": round(float(p99), 3),
        "mean_ms": round(float(ms.mean()), 3),
        "max_ms": round(float(ms.max()), 3),
    }


def repeat_summary(seconds: list[float], rows: int) -> dict[str, Any]:
    med = statistics.median(seconds)
    return {
        "repeats": len(seconds),
        "seconds": [round(s, 4) for s in seconds],
        "median_s": round(med, 4),
        "min_s": round(min(seconds), 4),
        "max_s": round(max(seconds), 4),
        "rows": rows,
        "rows_per_s_median": round(rows / med, 1) if med > 0 else None,
    }


def _dir_bytes(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


# ---- studies ---------------------------------------------------------------
def _offline(p: Platform, reg: Any, head: str, spine: pa.Table, bc: BenchConfig) -> dict[str, Any]:
    src = reg.definition.source
    policy = CutoffPolicy("as_known")
    n = spine.num_rows

    def retrieve(r: HistoricalRetriever, table: pa.Table) -> float:
        _, s = timed(lambda: r.get_historical_features(table, reg, {src: head}, policy))
        return s

    default = [retrieve(p.retriever, spine) for _ in range(bc.repeats)]
    out: dict[str, Any] = {
        "observations": n,
        "observation_batch_size": p.cfg.limits.observation_batch_size,
        "retrieval": repeat_summary(default, n),
    }
    if n > bc.small_batch:
        limits = p.cfg.limits.model_copy(update={"observation_batch_size": bc.small_batch})
        small = HistoricalRetriever(p.snapshots, p.cfg.duckdb, limits)
        secs = [retrieve(small, spine) for _ in range(bc.repeats)]
        out["retrieval_small_batches"] = {
            **repeat_summary(secs, n),
            "observation_batch_size": bc.small_batch,
            "batches": -(-n // bc.small_batch),
        }
    scaling = []
    for frac in (0.25, 0.5):
        part = spine.slice(0, max(1, int(n * frac)))
        s = retrieve(p.retriever, part)
        scaling.append({"fraction": frac, "rows": part.num_rows, "seconds": round(s, 4)})
    scaling.append({"fraction": 1.0, "rows": n, "seconds": out["retrieval"]["median_s"]})
    out["observation_scaling"] = scaling
    return out


def _point_in_time(
    p: Platform, reg: Any, head: str, spine: pa.Table, watermark: dt.datetime, bc: BenchConfig
) -> dict[str, Any]:
    from featureops.training.negative_controls import latest_values_features

    fs = reg.definition
    sample = spine.slice(0, min(bc.oracle_sample, spine.num_rows))
    res = p.retriever.get_historical_features(
        sample, reg, {fs.source: head}, CutoffPolicy("as_known")
    )
    events = p.snapshots.read_table(head).to_pylist()
    expected = oracle_features(events, sample.to_pylist(), fs, ("customer_id",))
    mismatches = 0
    compared = 0
    for s, o in zip(res.table.to_pylist(), expected, strict=True):
        for name in fs.feature_names:
            compared += 1
            if not values_equal(s[name], o[name]):
                mismatches += 1
    leaky = latest_values_features(p.retriever, sample, reg, head, watermark)
    leaky_rows = leaky.to_pylist()
    leaky_disagree = sum(
        1
        for s, o in zip(leaky_rows, expected, strict=True)
        if any(not values_equal(s[nm], o[nm]) for nm in fs.feature_names)
    )
    return {
        "observations": sample.num_rows,
        "values_compared": compared,
        "sql_vs_oracle_mismatches": mismatches,
        "sql_audit": audit_point_in_time(res.table, [fs.name])["feature_sets"][fs.name],
        "leaky_join_audit": audit_point_in_time(leaky, [fs.name])["feature_sets"][fs.name],
        "leaky_join_rows_disagreeing_with_oracle": leaky_disagree,
    }


def _materialization(p: Platform, reg: Any, watermark: dt.datetime) -> dict[str, Any]:
    from featureops.materialize.parity import check_parity, sample_generation_keys

    rep, s_init = timed(lambda: p.materializer.materialize(FSV))
    replay, s_replay = timed(lambda: p.materializer.materialize(FSV))
    gen = p.online.get_generation(rep.generation_id)
    fs = reg.definition
    entity = p.snapshots.get_schema(fs.source, fs.source_schema_version).entity
    keys = sample_generation_keys(p.online, gen.generation_id, 1000)
    parity, s_parity = timed(lambda: check_parity(p.retriever, p.online, reg, entity, keys, gen))
    # interrupted write, then a timed retry (a different as_of -> a new generation)
    prev_batch = p.materializer.write_batch
    p.materializer.write_batch = max(10, rep.rows // 4)
    as_of2 = watermark - dt.timedelta(days=1)
    os.environ[FAILPOINT_ENV] = "materialize.mid_write:raise"
    crashed = False
    try:
        p.materializer.materialize(FSV, as_of2, allow_backwards=True)
    except SimulatedCrash:
        crashed = True
    finally:
        os.environ.pop(FAILPOINT_ENV, None)
    staging = p.materializer.reconcile(FSV)["staging_generations"]
    retry, s_retry = timed(lambda: p.materializer.materialize(FSV, as_of2, allow_backwards=True))
    p.materializer.write_batch = prev_batch
    p.materializer.rollback(FSV, rep.generation_id, reason="benchmark cleanup")
    return {
        "initial": {
            "rows": rep.rows,
            "seconds": round(s_init, 4),
            "rows_per_s": round(rep.rows / s_init, 1),
        },
        "replay": {"status": replay.status, "seconds": round(s_replay, 4)},
        "parity": {
            "entities": parity.compared_entities,
            "values": parity.compared_values,
            "mismatches": parity.mismatches,
            "seconds": round(s_parity, 4),
        },
        "interrupted_write": {
            "crashed": crashed,
            "staging_generations_after_crash": len(staging),
            "retry_status": retry.status,
            "retry_seconds": round(s_retry, 4),
            "retry_rows": retry.rows,
        },
    }


def _online_lookup(p: Platform, gen_id: str, bc: BenchConfig) -> dict[str, Any]:
    from featureops.materialize.parity import sample_generation_keys

    keys = sample_generation_keys(p.online, gen_id, 100_000)
    rng = random.Random(bc.seed)
    single = []
    for _ in range(bc.lookup_samples):
        k = [rng.choice(keys)]
        _, s = timed(lambda k=k: p.online.get_features(k, FSV))  # type: ignore[misc]
        single.append(s)
    batch = []
    for _ in range(max(10, bc.lookup_samples // 10)):
        ks = [rng.choice(keys) for _ in range(100)]
        _, s = timed(lambda ks=ks: p.online.get_features(ks, FSV))  # type: ignore[misc]
        batch.append(s)
    return {
        "keys_available": len(keys),
        "single_key": summarize(single),
        "batch_100": summarize(batch),
    }


def _ml_lifecycle(
    p: Platform, reg: Any, head: str, observations: pa.Table, watermark: dt.datetime, seed: int
) -> dict[str, Any]:
    from featureops.serving.release import ReleaseManager
    from featureops.training.dataset import build_training_dataset
    from featureops.training.model import create_bundle, train_models

    ds, s_ds = timed(
        lambda: build_training_dataset(
            p.ws, p.registry, p.retriever, observations, reg, head, watermark, seed=seed
        )
    )
    run, s_train = timed(
        lambda: train_models(p.ws, p.registry, ds, seed=seed, threads=p.cfg.limits.cpu_threads)
    )
    bundle, s_bundle = timed(lambda: create_bundle(p.ws, p.registry, run.run_id))
    rm = ReleaseManager(p)
    gates, s_gates = timed(lambda: rm.validate(bundle["bundle_id"]))
    promoted = False
    s_promote = None
    if gates.passed:
        _, s_promote = timed(lambda: rm.promote(bundle["bundle_id"], reason="benchmark"))
        promoted = True
    m = run.manifest

    def pick(d: dict[str, Any]) -> dict[str, Any]:
        return {k: d.get(k) for k in ("roc_auc", "pr_auc", "brier", "f1", "n", "prevalence")}

    return {
        "dataset_rows": ds.manifest["rows"],
        "splits": ds.manifest["splits"],
        "leakage_audit_passed": ds.manifest["audit"]["passed"],
        "selected_model": m["selected_model"],
        "test": pick(m["test"]),
        "test_dummy_baseline": pick(m["test_baseline_dummy"]),
        "test_inference_seconds": m.get("test_inference_seconds"),
        "seconds": {
            "dataset_build": round(s_ds, 4),
            "train_all_candidates": round(s_train, 4),
            "bundle": round(s_bundle, 4),
            "release_gates": round(s_gates, 4),
            "promote": round(s_promote, 4) if s_promote is not None else None,
        },
        "gates_passed": gates.passed,
        "promoted": promoted,
    }


def _prediction(p: Platform, keys: list[list[str]], bc: BenchConfig) -> dict[str, Any]:
    from featureops.serving.predictor import PredictionService

    svc = PredictionService(p)
    rng = random.Random(bc.seed + 1)
    svc.predict([keys[0]])  # warm-up: loads and verifies the bundle once
    single = []
    for _ in range(bc.lookup_samples // 2):
        k = [rng.choice(keys)]
        _, s = timed(lambda k=k: svc.predict(k))  # type: ignore[misc]
        single.append(s)
    batch = []
    for _ in range(max(10, bc.lookup_samples // 20)):
        ks = [rng.choice(keys) for _ in range(100)]
        _, s = timed(lambda ks=ks: svc.predict(ks))  # type: ignore[misc]
        batch.append(s)
    return {"single": summarize(single), "batch_100": summarize(batch), "warm": True}


def _http(p: Platform, keys: list[list[str]], bc: BenchConfig) -> dict[str, Any]:
    import uvicorn

    from featureops.serving.app import create_app

    server = uvicorn.Server(
        uvicorn.Config(create_app(p), host="127.0.0.1", port=0, log_level="warning", workers=1)
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 30
    while not server.started:
        if time.monotonic() > deadline or not thread.is_alive():
            raise RuntimeError("benchmark server did not start")
        time.sleep(0.05)
    port = server.servers[0].sockets[0].getsockname()[1]
    bodies = {
        "predict": ("/v1/predict", lambda k: {"entities": [{"key": k}]}),
        "features_retrieve": (
            "/v1/features:retrieve",
            lambda k: {"feature_set_version": FSV, "entities": [{"key": k}]},
        ),
    }
    out: dict[str, Any] = {"transport": "HTTP/1.1 over loopback 127.0.0.1", "endpoints": {}}
    try:
        for name, (path, make) in bodies.items():
            levels = []
            for conc in bc.concurrency:
                per = max(1, bc.http_requests // conc)
                lat: list[float] = []
                errors = [0]
                lock = threading.Lock()

                def worker(
                    wid: int,
                    per: int = per,
                    path: str = path,
                    make: Any = make,
                    lat: list[float] = lat,
                    errors: list[int] = errors,
                    lock: threading.Lock = lock,
                ) -> None:
                    rng = random.Random(bc.seed * 100 + wid)
                    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
                    mine: list[float] = []
                    bad = 0
                    try:
                        for _ in range(per):
                            body = json.dumps(make(rng.choice(keys)))
                            start = time.perf_counter()
                            conn.request("POST", path, body, {"Content-Type": "application/json"})
                            resp = conn.getresponse()
                            resp.read()
                            mine.append(time.perf_counter() - start)
                            bad += resp.status != 200
                    finally:
                        conn.close()
                    with lock:
                        lat.extend(mine)
                        errors[0] += bad

                workers = [threading.Thread(target=worker, args=(i,)) for i in range(conc)]
                wall_start = time.perf_counter()
                for w in workers:
                    w.start()
                for w in workers:
                    w.join()
                wall = time.perf_counter() - wall_start
                levels.append(
                    {
                        "concurrency": conc,
                        **summarize(lat),
                        "errors": errors[0],
                        "throughput_rps": round(len(lat) / wall, 1),
                    }
                )
            out["endpoints"][name] = levels
    finally:
        server.should_exit = True
        thread.join(timeout=15)
    return out


# ---- profile driver ---------------------------------------------------------
def run_profile(cfg: FeatureOpsConfig, bc: BenchConfig) -> dict[str, Any]:
    from featureops.bench.env import peak_rss_bytes
    from featureops.demo.generator import source_schema

    shape = PROFILES[bc.profile]
    sc = ScenarioConfig(
        n_customers=shape["n_customers"], days=shape["days"], seed=bc.seed, obs_start_day=7
    )
    data, s_gen = timed(lambda: generate(sc))
    clock = FixedClock(sc.start_dt)
    p = Platform(cfg, clock)
    repo = p.repo()
    fs = repo.feature_sets[FSV]
    reg = p.features.register(fs, repo.source_for(fs))
    schema = source_schema()

    def ingest_all() -> str:
        head = None
        for b in data.batches:
            clock.set(b.ingest_at)
            head = p.snapshots.ingest(schema, b.table, watermark=b.watermark).snapshot_id
        assert head is not None
        return head

    head, s_ingest = timed(ingest_all)
    snap = p.snapshots.get_snapshot(head)
    watermark = snap.watermark
    clock.set(watermark + dt.timedelta(minutes=30))
    obs = data.observations.filter(
        pc.less_equal(data.observations.column("prediction_time"), watermark)
    )
    spine = obs.drop_columns(["label", "label_available_at"])
    result: dict[str, Any] = {
        "profile": bc.profile,
        "scenario": {**shape, "seed": bc.seed, "obs_fraction": sc.obs_fraction},
        "synthetic_data": True,
        "data": {
            "events_generated": data.stats["events_total"],
            "snapshot_rows": snap.row_count,
            "snapshot_files": len(snap.files),
            "snapshots": len(p.snapshots.list_snapshots(schema.source_id)),
            "observations": obs.num_rows,
            "features": len(fs.features),
            "source_bytes_on_disk": _dir_bytes(p.ws.sources_dir),
            "generate_seconds": round(s_gen, 4),
            "ingest_seconds_total": round(s_ingest, 4),
            "ingest_batches": len(data.batches),
        },
    }
    result["offline"] = _offline(p, reg, head, spine, bc)
    if bc.profile in ORACLE_PROFILES:
        result["point_in_time"] = _point_in_time(p, reg, head, spine, watermark, bc)
    result["materialization"] = _materialization(p, reg, watermark)
    gen = p.online.current(FSV)
    assert gen is not None
    result["online_lookup"] = _online_lookup(p, gen.generation_id, bc)
    result["ml_lifecycle"] = _ml_lifecycle(p, reg, head, data.observations, watermark, bc.seed)
    raw_keys = sorted({str(k) for k in spine.column("customer_id").to_pylist()})
    keys = [[k] for k in raw_keys]
    clock.set(watermark + dt.timedelta(hours=1))
    if result["ml_lifecycle"]["promoted"]:
        result["prediction"] = _prediction(p, keys, bc)
        if bc.http:
            result["http"] = _http(p, keys, bc)
    result["workspace_bytes"] = _dir_bytes(p.ws.root)
    peak = peak_rss_bytes()
    result["peak_rss_mib"] = round(peak / 2**20, 1) if peak else None
    result["as_of"] = iso(watermark)
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run one benchmark profile (internal).")
    ap.add_argument("--config", required=True)
    ap.add_argument("--root", required=True, help="Throwaway workspace directory.")
    ap.add_argument("--out", required=True, help="JSON result file.")
    ap.add_argument("--bench", required=True, help="BenchConfig as JSON.")
    ap.add_argument("--keep", action="store_true")
    args = ap.parse_args(argv)
    raw = json.loads(args.bench)
    bc = BenchConfig(**{**raw, "concurrency": tuple(raw["concurrency"])})
    root = Path(args.root)
    if root.exists():
        raise SystemExit(f"refusing to reuse an existing workspace: {root.name}")
    cfg = load_config(Path(args.config)).model_copy(update={"root": root.resolve()})
    try:
        res = run_profile(cfg, bc)
        res["bench_config"] = asdict(bc)
        Path(args.out).write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    finally:
        if not args.keep:
            shutil.rmtree(root, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
