"""CPU model training, evaluation, local run tracking and model bundles.

* Preprocessing (imputation, scaling, one-hot) is fitted on the training
  split only, inside a scikit-learn ``Pipeline`` that is persisted with the
  model, so serving applies exactly the frozen transform.
* Candidates: a prior-only dummy baseline, two regularized logistic
  regressions and a small histogram gradient boosting model (bounded depth
  and iterations). Native thread pools (OpenMP/BLAS) are capped with
  ``threadpoolctl`` (default 2 threads). Selection uses validation PR-AUC
  only, with near ties (within ``SELECTION_TOLERANCE``) resolved toward the
  simpler model; the test split is evaluated once for the selected model.
* Reproducibility: given a dataset (bitwise deterministic, see
  ``offline.historical``), fitted models produce bitwise identical
  predictions across processes and thread counts (verified for the shipped
  candidates). Bundle identity therefore includes a digest of the selected
  model's test-split predictions rather than the pickle bytes.
* Model artifacts are trusted-local only: joblib/pickle can execute code on
  load. Bundles are loaded only from the workspace artifact directory after
  verifying the recorded SHA-256 and the scikit-learn version.
"""

from __future__ import annotations

import hashlib
import json
import platform
import shutil
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import joblib
import numpy as np
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    log_loss,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from featureops.errors import IntegrityError, InvalidInputError, NotFoundError
from featureops.hashing import canonical_json, file_sha256, short_id
from featureops.locking import WriterLock
from featureops.paths import Workspace
from featureops.registry.store import Registry
from featureops.timeutil import Clock, SystemClock, iso
from featureops.training.dataset import TrainingDataset

RUN_KIND = "training_run"
BUNDLE_KIND = "bundle"
NUMERIC = {"int64", "float64"}
MISSING_TOKEN = "__missing__"


def to_float(x: np.ndarray) -> np.ndarray:
    out = np.empty(x.shape, dtype=float)
    for idx, v in np.ndenumerate(x):
        out[idx] = np.nan if v is None else float(v)
    return out


def to_str(x: np.ndarray) -> np.ndarray:
    out = np.empty(x.shape, dtype=object)
    for idx, v in np.ndenumerate(x):
        out[idx] = MISSING_TOKEN if v is None else str(v)
    return out


def feature_matrix(
    rows: Sequence[Mapping[str, Any]], features: Sequence[Mapping[str, str]]
) -> np.ndarray:
    """Object matrix in bundle feature order; ``None`` marks missing values."""
    names = [f["name"] for f in features]
    mat = np.empty((len(rows), len(names)), dtype=object)
    for i, row in enumerate(rows):
        for j, name in enumerate(names):
            mat[i, j] = row.get(name)
    return mat


def build_preprocessor(features: Sequence[Mapping[str, str]]) -> ColumnTransformer:
    num_idx = [i for i, f in enumerate(features) if f["dtype"] in NUMERIC]
    cat_idx = [i for i, f in enumerate(features) if f["dtype"] not in NUMERIC]
    transformers: list[tuple[str, Any, list[int]]] = []
    if num_idx:
        transformers.append(
            (
                "num",
                Pipeline(
                    [
                        ("to_float", FunctionTransformer(to_float, validate=False)),
                        (
                            "impute",
                            SimpleImputer(
                                strategy="median", add_indicator=True, keep_empty_features=True
                            ),
                        ),
                        ("scale", StandardScaler()),
                    ]
                ),
                num_idx,
            )
        )
    if cat_idx:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("to_str", FunctionTransformer(to_str, validate=False)),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                cat_idx,
            )
        )
    return ColumnTransformer(transformers, remainder="drop")


# simplest first; used to break near ties in validation PR-AUC
COMPLEXITY_ORDER = ("logreg_a10", "logreg_a1", "hgb_d3")
SELECTION_TOLERANCE = 0.005


def select_model(val_pr_auc: Mapping[str, float | None]) -> str:
    """Simplest contender whose validation PR-AUC is within tolerance of the best."""
    scores = {n: (v if v is not None else -1.0) for n, v in val_pr_auc.items()}
    best = max(scores.values())
    for name in COMPLEXITY_ORDER:
        if name in scores and scores[name] >= best - SELECTION_TOLERANCE:
            return name
    return max(scores, key=lambda n: (scores[n], n))


def prediction_digest(p: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(p, dtype=np.float64).tobytes()).hexdigest()


def candidate_models(seed: int) -> dict[str, Any]:
    return {
        "dummy_prior": DummyClassifier(strategy="prior"),
        # alpha = 1/C (scikit-learn >= 1.10 naming): strong and mild L2 regularization
        "logreg_a10": LogisticRegression(alpha=10.0, max_iter=2000),
        "logreg_a1": LogisticRegression(alpha=1.0, max_iter=2000),
        "hgb_d3": HistGradientBoostingClassifier(
            max_depth=3,
            max_iter=150,
            learning_rate=0.08,
            random_state=seed,
            early_stopping=False,
        ),
    }


def best_f1_threshold(y: np.ndarray, p: np.ndarray) -> float:
    best_t, best_f1 = 0.5, -1.0
    for t in np.unique(np.round(p, 4)):
        pred = p >= t
        tp = int(np.sum(pred & (y == 1)))
        fp = int(np.sum(pred & (y == 0)))
        fn = int(np.sum(~pred & (y == 1)))
        f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
        if f1 > best_f1:
            best_t, best_f1 = float(t), f1
    return best_t


def classification_metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict[str, Any]:
    pred = (p >= threshold).astype(int)
    n, pos = len(y), int(np.sum(y))
    both = 0 < pos < n
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y, pred, labels=[0, 1]).ravel())
    precision = tp / (tp + fp) if (tp + fp) else None
    recall = tp / (tp + fn) if (tp + fn) else None
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else None
    return {
        "n": n,
        "positives": pos,
        "prevalence": pos / n if n else None,
        "roc_auc": float(roc_auc_score(y, p)) if both else None,
        "pr_auc": float(average_precision_score(y, p)) if both else None,
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, np.clip(p, 1e-12, 1 - 1e-12), labels=[0, 1])),
        "threshold": threshold,
        "accuracy": (tp + tn) / n if n else None,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "undefined": [] if both else ["roc_auc", "pr_auc (single class)"],
    }


def package_versions() -> dict[str, str]:
    import duckdb
    import pyarrow
    import scipy

    return {
        "python": platform.python_version(),
        "scikit-learn": sklearn.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "joblib": joblib.__version__,
        "duckdb": duckdb.__version__,
        "pyarrow": pyarrow.__version__,
    }


@dataclass
class TrainingRun:
    run_id: str
    manifest: dict[str, Any]


def _xy(
    ds: TrainingDataset, split: str, features: list[dict[str, str]]
) -> tuple[np.ndarray, np.ndarray]:
    part = ds.split(split)
    rows = part.select([f["name"] for f in features]).to_pylist()
    y = np.asarray(part.column("label").to_pylist(), dtype=int)
    return feature_matrix(rows, features), y


def train_models(
    ws: Workspace,
    registry: Registry,
    ds: TrainingDataset,
    *,
    seed: int = 0,
    clock: Clock | None = None,
    allow_failed_audit: bool = False,
    threads: int = 2,
) -> TrainingRun:
    """Train candidates on train, select on validation, report test once."""
    if not ds.manifest["audit"]["passed"] and not allow_failed_audit:
        raise InvalidInputError(
            f"dataset {ds.dataset_id} failed the leakage audit; refusing to train "
            "(negative-control experiments must opt in explicitly)"
        )
    clock = clock or SystemClock()
    identity = {
        "dataset_id": ds.dataset_id,
        "candidates": sorted(candidate_models(seed)),
        "selection": (
            f"max validation pr_auc (dummy excluded); ties within {SELECTION_TOLERANCE} "
            f"-> simplest of {list(COMPLEXITY_ORDER)}"
        ),
        "seed": seed,
        "packages": package_versions(),
    }
    run_id = short_id("run", identity)
    existing = registry.find_object(RUN_KIND, run_id)
    if existing is not None:
        path = ws.resolve(str(existing.manifest["model_path"]))
        if path.is_file() and file_sha256(path) == existing.manifest["model_sha256"]:
            return TrainingRun(run_id, existing.manifest)  # immutable: reuse, never overwrite
        raise IntegrityError(f"run {run_id} exists but its model artifact is missing/corrupt")
    features: list[dict[str, str]] = list(ds.manifest["features"])
    x_tr, y_tr = _xy(ds, "train", features)
    x_va, y_va = _xy(ds, "validation", features)
    x_te, y_te = _xy(ds, "test", features)
    results: dict[str, Any] = {}
    fitted: dict[str, Pipeline] = {}
    with threadpool_limits(limits=threads):
        for name, est in candidate_models(seed).items():
            t0 = time.monotonic()
            pipe = Pipeline([("prep", build_preprocessor(features)), ("model", est)])
            pipe.fit(x_tr, y_tr)
            fit_s = time.monotonic() - t0
            p_va = pipe.predict_proba(x_va)[:, 1]
            thr = best_f1_threshold(y_va, p_va)
            results[name] = {
                "fit_seconds": round(fit_s, 4),
                "validation": classification_metrics(y_va, p_va, thr),
                "validation_prediction_digest": prediction_digest(p_va),
            }
            fitted[name] = pipe
        best = select_model(
            {n: r["validation"]["pr_auc"] for n, r in results.items() if n != "dummy_prior"}
        )
        thr = float(results[best]["validation"]["threshold"])
        model = fitted[best]
        t0 = time.monotonic()
        p_te = model.predict_proba(x_te)[:, 1]
        infer_s = time.monotonic() - t0
        base_te = fitted["dummy_prior"].predict_proba(x_te)[:, 1]
    test_metrics = classification_metrics(y_te, p_te, thr)
    run_dir = ws.artifacts_dir / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    model_path = run_dir / "model.joblib"
    joblib.dump(model, model_path)
    manifest = {
        "run_id": run_id,
        **identity,
        "dataset_kind": ds.manifest["kind"],
        "feature_set": ds.manifest["feature_set"],
        "fingerprint": ds.manifest["fingerprint"],
        "snapshot_id": ds.manifest["snapshot_id"],
        "training_cutoff": ds.manifest["training_cutoff"],
        "audit_passed": ds.manifest["audit"]["passed"],
        "features": features,
        "selected_model": best,
        "threshold": thr,
        "test_prediction_digest": prediction_digest(p_te),
        "threads": threads,
        "candidates_validation": results,
        "test": test_metrics,
        "test_baseline_dummy": classification_metrics(y_te, base_te, 0.5),
        "test_inference_seconds": round(infer_s, 5),
        "splits": ds.manifest["splits"],
        "model_path": ws.rel(model_path),
        "model_sha256": file_sha256(model_path),
        "created_at": iso(clock.now()),
        "synthetic_data": True,
    }
    (run_dir / "run.json").write_text(
        json.dumps(json.loads(canonical_json(manifest)), indent=2), encoding="utf-8"
    )
    with WriterLock(ws.lock_path), registry.tx() as tx:
        if tx.put_object(RUN_KIND, run_id, manifest, name=ds.dataset_id, identity=identity):
            tx.audit("training.run", run_id, {"selected": best, "dataset_id": ds.dataset_id})
    return TrainingRun(run_id, manifest)


def create_bundle(
    ws: Workspace,
    registry: Registry,
    run_id: str,
    *,
    missing_entity_policy: str = "empty_history",
    stale_policy: str = "reject",
    clock: Clock | None = None,
) -> dict[str, Any]:
    """Package a training run into an immutable candidate model bundle."""
    if missing_entity_policy not in ("empty_history", "reject"):
        raise InvalidInputError("missing_entity_policy must be empty_history or reject")
    if stale_policy not in ("reject", "flag"):
        raise InvalidInputError("stale_policy must be reject or flag")
    clock = clock or SystemClock()
    run = registry.get_object(RUN_KIND, run_id).manifest
    src = ws.resolve(str(run["model_path"]))
    if file_sha256(src) != run["model_sha256"]:
        raise IntegrityError(f"run {run_id} model artifact checksum mismatch")
    # Identity: the run, the serving contract and the selected model's behaviour
    # (digest of its test-split predictions). Pickle bytes are not part of it:
    # they are recorded, and the checksum enforced, in the manifest.
    identity = {
        "run_id": run_id,
        "model_name": run["selected_model"],
        "test_prediction_digest": run["test_prediction_digest"],
        "feature_set": run["feature_set"],
        "fingerprint": run["fingerprint"],
        "features": run["features"],
        "missing_entity_policy": missing_entity_policy,
        "stale_policy": stale_policy,
    }
    bundle_id = short_id("bnd", identity)
    bdir = ws.artifacts_dir / "bundles" / bundle_id
    bdir.mkdir(parents=True, exist_ok=True)
    dst = bdir / "model.joblib"
    if not dst.exists() or file_sha256(dst) != run["model_sha256"]:
        shutil.copyfile(src, dst)
    manifest = {
        "bundle_id": bundle_id,
        **identity,
        "model_sha256": run["model_sha256"],
        "threshold": run["threshold"],
        "model_name": run["selected_model"],
        "model_path": ws.rel(dst),
        "dataset_id": run["dataset_id"],
        "dataset_kind": run["dataset_kind"],
        "snapshot_id": run["snapshot_id"],
        "training_cutoff": run["training_cutoff"],
        "audit_passed": run["audit_passed"],
        "metrics": {
            "validation": run["candidates_validation"][run["selected_model"]]["validation"],
            "validation_baseline": run["candidates_validation"]["dummy_prior"]["validation"],
            "test": run["test"],
            "test_baseline": run["test_baseline_dummy"],
        },
        "packages": run["packages"],
        "created_at": iso(clock.now()),
        "synthetic_data": True,
    }
    (bdir / "bundle.json").write_text(
        json.dumps(json.loads(canonical_json(manifest)), indent=2), encoding="utf-8"
    )
    (bdir / "MODEL_CARD.md").write_text(model_card(manifest), encoding="utf-8")
    with WriterLock(ws.lock_path), registry.tx() as tx:
        if tx.put_object(
            BUNDLE_KIND, bundle_id, manifest, name=run["feature_set"], identity=identity
        ):
            tx.set_status(BUNDLE_KIND, bundle_id, "candidate")
            tx.audit("bundle.create", bundle_id, {"run_id": run_id})
    return manifest


def _fmt(v: Any) -> str:
    return "n/a" if v is None else f"{v:.4f}" if isinstance(v, float) else str(v)


def model_card(m: dict[str, Any]) -> str:
    v, t = m["metrics"]["validation"], m["metrics"]["test"]
    tb = m["metrics"]["test_baseline"]
    lines = [
        f"# Model card: {m['bundle_id']}",
        "",
        "**Synthetic data only.** Metrics describe a generated e-commerce scenario and say",
        "nothing about real customers or business value. Not for real decisions.",
        "",
        f"- Model: `{m['model_name']}` (scikit-learn {m['packages']['scikit-learn']}, CPU)",
        f"- Task: next-24h purchase (synthetic), threshold {m['threshold']:.4f} "
        "(max-F1 on validation)",
        f"- Feature set: `{m['feature_set']}` fingerprint `{m['fingerprint'][:16]}`",
        f"- Dataset: `{m['dataset_id']}` ({m['dataset_kind']}), snapshot `{m['snapshot_id']}`",
        f"- Training cutoff: {m['training_cutoff']}; leakage audit passed: {m['audit_passed']}",
        f"- Missing entity policy: {m['missing_entity_policy']}; stale policy: {m['stale_policy']}",
        "",
        "| split | PR-AUC | ROC-AUC | Brier | F1 | prevalence | n |",
        "|---|---|---|---|---|---|---|",
        f"| validation | {_fmt(v['pr_auc'])} | {_fmt(v['roc_auc'])} | {_fmt(v['brier'])} | "
        f"{_fmt(v['f1'])} | {_fmt(v['prevalence'])} | {v['n']} |",
        f"| test | {_fmt(t['pr_auc'])} | {_fmt(t['roc_auc'])} | {_fmt(t['brier'])} | "
        f"{_fmt(t['f1'])} | {_fmt(t['prevalence'])} | {t['n']} |",
        f"| test (dummy prior) | {_fmt(tb['pr_auc'])} | {_fmt(tb['roc_auc'])} | "
        f"{_fmt(tb['brier'])} | {_fmt(tb['f1'])} | {_fmt(tb['prevalence'])} | {tb['n']} |",
        "",
        "Artifact is a joblib pickle: load only from the trusted workspace after checksum",
        "verification. Do not load bundles from untrusted sources.",
    ]
    return "\n".join(lines) + "\n"


def load_bundle_model(ws: Workspace, manifest: dict[str, Any]) -> Pipeline:
    """Verify location, checksum and library version, then deserialize (trusted-local)."""
    path = ws.resolve(str(manifest["model_path"]))
    if ws.artifacts_dir.resolve() not in path.parents:
        raise IntegrityError("bundle model is outside the trusted artifact directory")
    if not path.is_file():
        raise NotFoundError(f"bundle model file missing for {manifest['bundle_id']}")
    if file_sha256(path) != manifest["model_sha256"]:
        raise IntegrityError(f"bundle {manifest['bundle_id']} model checksum mismatch")
    if manifest["packages"]["scikit-learn"] != sklearn.__version__:
        raise IntegrityError(
            "scikit-learn version differs from the version the bundle was built with",
            details={
                "bundle": manifest["packages"]["scikit-learn"],
                "runtime": sklearn.__version__,
            },
        )
    model = joblib.load(path)  # trusted artifact (verified above)
    if not isinstance(model, Pipeline):
        raise IntegrityError("bundle artifact is not a scikit-learn Pipeline")
    return model
