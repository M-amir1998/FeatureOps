"""Security controls: paths, untrusted artifacts, YAML, SQL literals, API, bind.

All inputs are synthetic. No test opens a non-loopback socket: the serve
command is exercised with ``uvicorn.run`` replaced by a recorder.
"""

from __future__ import annotations

import importlib.util
import pickle
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pyarrow as pa
import pytest
import sklearn
import uvicorn
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from featureops.cli.main import _register_subcommands, app
from featureops.config import default_config, load_config
from featureops.contracts.repo import load_repo
from featureops.contracts.schema import TS_TYPE
from featureops.errors import IntegrityError, InvalidInputError, PathPolicyError
from featureops.offline.historical import CutoffPolicy, compile_feature_set_sql
from featureops.paths import Workspace
from featureops.platform import Platform
from featureops.serving.app import MAX_BODY_BYTES, create_app
from featureops.training.model import load_bundle_model
from tests.conftest import small_scenario
from tests.helpers import ts

REPO = Path(__file__).resolve().parents[2]
FSV = "customer_activity@v1"
TOKEN = "unit-test-token-0123456789"  # synthetic, test-only


# ---- paths ------------------------------------------------------------------
@pytest.mark.parametrize(
    "rel",
    [
        "../x",
        "a/../../x",
        "..\\..\\x",
        "a\\..\\..\\x",
        "C:\\x",
        "C:x",
        "\\\\srv\\share\\x",
        "/etc/passwd",
        "\\x",
        "a\x00b",
        "",
        "a//b",
    ],
)
def test_manifest_paths_cannot_escape_the_workspace(tmp_path: Path, rel: str) -> None:
    ws = Workspace.create(tmp_path / "ws")
    with pytest.raises(PathPolicyError):
        ws.resolve(rel)


def _evil_pickle(marker: Path) -> bytes:
    class Evil:
        def __reduce__(self) -> tuple[Any, ...]:
            return (Path.touch, (marker,))

    return pickle.dumps(Evil())


def test_untrusted_model_files_are_never_deserialized(tmp_path: Path) -> None:
    ws = Workspace.create(tmp_path / "ws")
    marker = tmp_path / "payload-ran"
    model = ws.artifacts_dir / "bundles" / "bnd_evil" / "model.joblib"
    model.parent.mkdir(parents=True)
    model.write_bytes(_evil_pickle(marker))
    from featureops.hashing import file_sha256

    base = {
        "bundle_id": "bnd_evil",
        "model_path": ws.rel(model),
        "packages": {"scikit-learn": sklearn.__version__},
    }
    with pytest.raises(IntegrityError, match="checksum"):  # checksum not the recorded one
        load_bundle_model(ws, {**base, "model_sha256": "0" * 64})
    stale = {"scikit-learn": "0.0.1"}  # checksum ok, library version differs
    with pytest.raises(IntegrityError, match="version"):
        load_bundle_model(ws, {**base, "model_sha256": file_sha256(model), "packages": stale})
    with pytest.raises(PathPolicyError):  # tampered manifest path
        load_bundle_model(ws, {**base, "model_path": "../outside/model.joblib"})
    other = ws.datasets_dir / "x" / "model.joblib"
    other.parent.mkdir(parents=True)
    other.write_bytes(model.read_bytes())
    with pytest.raises(IntegrityError, match="outside the trusted artifact directory"):
        load_bundle_model(
            ws, {**base, "model_path": ws.rel(other), "model_sha256": file_sha256(other)}
        )
    assert not marker.exists()


# ---- YAML -------------------------------------------------------------------
def _repo_copy(tmp_path: Path) -> Path:
    dst = tmp_path / "repo"
    shutil.copytree(REPO / "feature_repo", dst)
    return dst


def _edit_feature_set(repo: Path, old: str, new: str) -> None:
    path = repo / "feature_sets" / "customer_activity_v1.yaml"
    text = path.read_text(encoding="utf-8")
    assert old in text
    path.write_text(text.replace(old, new, 1), encoding="utf-8")


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ('!!python/object/apply:os.system ["echo unsafe"]', "invalid or unsafe YAML"),
        ("a: &x [1, 2]\nb: *x\n", "anchors/aliases"),
        ("a: [1, 2\n", "invalid or unsafe YAML"),
    ],
)
def test_unsafe_yaml_is_refused_without_leaking_paths(
    tmp_path: Path, payload: str, message: str
) -> None:
    repo = _repo_copy(tmp_path)
    (repo / "entities.yaml").write_text(payload, encoding="utf-8")
    with pytest.raises(InvalidInputError, match=message) as exc:
        load_repo(repo)
    assert str(tmp_path) not in exc.value.message and "entities.yaml" in exc.value.message
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(payload, encoding="utf-8")
    with pytest.raises(InvalidInputError, match=message):
        load_config(cfg)


def test_oversized_yaml_is_refused_before_parsing(tmp_path: Path) -> None:
    repo = _repo_copy(tmp_path)
    (repo / "entities.yaml").write_text("# pad\n" * 50_000, encoding="utf-8")
    with pytest.raises(InvalidInputError, match="exceeds"):
        load_repo(repo)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("name: purchase_count_7d", "name: 'x\"; DROP TABLE feature_rows; --'"),
        (
            "filters: [{field: event_type, op: eq, value: purchase}]",
            "filters: [{field: \"event_type = 'purchase' OR 1=1 --\", op: eq, value: purchase}]",
        ),
        ("entity: customer", "entity: 'customer; DROP TABLE x'"),
    ],
)
def test_identifiers_in_definitions_are_validated(tmp_path: Path, old: str, new: str) -> None:
    repo = _repo_copy(tmp_path)
    _edit_feature_set(repo, old, new)
    with pytest.raises(InvalidInputError):
        load_repo(repo)


INJECTION = "purchase' OR '1'='1' --"


def test_undeclared_filter_literals_are_refused_at_registration(tmp_path: Path) -> None:
    repo = _repo_copy(tmp_path)
    _edit_feature_set(
        repo,
        "filters: [{field: event_type, op: eq, value: purchase}]",
        f'filters: [{{field: event_type, op: eq, value: "{INJECTION}"}}]',
    )
    p = Platform(default_config(tmp_path / "ws", repo))
    r = p.repo()
    with pytest.raises(InvalidInputError, match="invalid"):
        p.features.register(r.feature_sets[FSV], r.source_for(r.feature_sets[FSV]))


def test_filter_literals_are_bound_parameters(tmp_path: Path) -> None:
    repo = _repo_copy(tmp_path)
    _edit_feature_set(
        repo,
        "filters: [{field: event_type, op: eq, value: purchase}]",
        f'filters: [{{field: event_type, op: eq, value: "{INJECTION}"}}]',
    )
    # registration also refuses undeclared category literals; declare this one so
    # the SQL path itself is exercised
    src = repo / "sources" / "customer_events.yaml"
    text = src.read_text(encoding="utf-8")
    old_cats = "categories: [view, cart, purchase]"
    assert old_cats in text
    src.write_text(
        text.replace(old_cats, f'categories: [view, cart, purchase, "{INJECTION}"]'),
        encoding="utf-8",
    )
    loaded = load_repo(repo)
    fs = loaded.feature_sets[FSV]
    sql, params = compile_feature_set_sql(fs, loaded.source_for(fs), "as_known")
    assert INJECTION not in sql and "OR '1'='1'" not in sql
    assert INJECTION in params.values()

    # executed: the literal matches nothing, where the honest filter matches rows
    def counts(feature_repo: Path, root: Path) -> list[int]:
        from featureops.config import DuckDBSettings
        from featureops.timeutil import FixedClock

        p = Platform(
            default_config(root, feature_repo, duckdb=DuckDBSettings(threads=1)),
            clock=FixedClock(ts(0)),
        )
        r = p.repo()
        p.features.register(r.feature_sets[FSV], r.source_for(r.feature_sets[FSV]))
        from featureops.demo.generator import generate

        schema = r.source_for(r.feature_sets[FSV])  # this repo's (possibly edited) schema
        head = None
        for b in generate(small_scenario()).batches:
            if b.ingest_at > ts(24 * 10):
                break
            p.clock.set(b.ingest_at)  # type: ignore[attr-defined]
            head = p.snapshots.ingest(schema, b.table, watermark=b.watermark).snapshot_id
        keys = [f"c{i:05d}" for i in range(1, 61)]
        obs = pa.table(
            {
                "observation_id": [f"o{i}" for i in range(len(keys))],
                "customer_id": keys,
                "prediction_time": pa.array([ts(24 * 9)] * len(keys), TS_TYPE),
                "cutoff_time": pa.array([ts(24 * 9)] * len(keys), TS_TYPE),
            }
        )
        reg = p.features.get(FSV)
        res = p.retriever.get_historical_features(
            obs, reg, {"customer_events": str(head)}, CutoffPolicy("as_known")
        )
        return [int(x) for x in res.table.column("purchase_count_7d").to_pylist()]

    honest = counts(REPO / "feature_repo", tmp_path / "honest")
    injected = counts(repo, tmp_path / "injected")
    assert sum(honest) > 0 and sum(injected) == 0


# ---- API --------------------------------------------------------------------
@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    p = Platform(default_config(tmp_path / "empty", REPO / "feature_repo"))
    with TestClient(create_app(p, auth_token=TOKEN)) as c:
        yield c


AUTH = {"Authorization": f"Bearer {TOKEN}"}


def test_route_inventory_has_no_sql_upload_or_history_routes(client: TestClient) -> None:
    routes = {
        (m, r.path)
        for r in client.app.routes  # type: ignore[attr-defined]
        if isinstance(r, APIRoute)
        for m in r.methods
    }
    assert routes == {
        ("GET", "/healthz"),
        ("GET", "/readyz"),
        ("GET", "/metrics"),
        ("GET", "/v1/feature-sets"),
        ("GET", "/v1/model"),
        ("POST", "/v1/features:retrieve"),
        ("POST", "/v1/predict"),
    }


def test_declared_oversized_body_is_rejected(client: TestClient) -> None:
    body = b'{"entities": [' + b" " * (MAX_BODY_BYTES + 1) + b"]}"
    r = client.post("/v1/predict", content=body, headers=AUTH)
    assert r.status_code == 413
    bad = client.post(
        "/v1/predict", content=b"{}", headers={**AUTH, "Content-Length": "not-a-number"}
    )
    assert 400 <= bad.status_code < 500  # rejected, never a server error


def test_streamed_body_is_counted_without_content_length(client: TestClient) -> None:
    def big() -> Iterator[bytes]:
        yield b'{"entities": ['
        for _ in range(MAX_BODY_BYTES // 1024 + 2):
            yield b" " * 1024
        yield b"]}"

    r = client.post(
        "/v1/predict", content=big(), headers={**AUTH, "Content-Type": "application/json"}
    )
    assert r.status_code == 413 and "Traceback" not in r.text
    small = client.post(
        "/v1/predict",
        content=iter([b'{"entities": [{"key": ["c00001"]}]}']),
        headers={**AUTH, "Content-Type": "application/json"},
    )
    assert small.status_code == 404  # parsed and routed: no model deployed here


@pytest.mark.parametrize(
    "header",
    [None, "Bearer wrong", f"bearer {TOKEN}", f"Bearer {TOKEN} ", b"Bearer \xff\xfe\xfd", ""],
)
def test_auth_rejects_without_server_errors(client: TestClient, header: object) -> None:
    headers = {} if header is None else {"Authorization": header}
    r = client.post(
        "/v1/predict",
        json={"entities": [{"key": ["c00001"]}]},
        headers=headers,  # type: ignore[arg-type]
    )
    assert r.status_code == 401 and r.json() == {"error": "unauthorized"}


def test_request_validation_bounds(client: TestClient) -> None:
    extra = client.post(
        "/v1/predict", json={"entities": [{"key": ["a"]}], "sql": "x"}, headers=AUTH
    )
    assert extra.status_code == 422
    many = client.post(
        "/v1/predict", json={"entities": [{"key": [str(i)]} for i in range(501)]}, headers=AUTH
    )
    assert many.status_code == 422
    wide = client.post("/v1/predict", json={"entities": [{"key": list("abcde")}]}, headers=AUTH)
    assert wide.status_code == 422


def test_error_bodies_do_not_leak_paths_or_tracebacks(client: TestClient, tmp_path: Path) -> None:
    for r in (
        client.post(
            "/v1/features:retrieve",
            json={"feature_set_version": "nope@v9", "entities": [{"key": ["a"]}]},
            headers=AUTH,
        ),
        client.get("/no-such-route"),
        client.post("/v1/predict", json={"entities": [{"key": ["a"]}]}, headers=AUTH),
    ):
        assert r.status_code in (404, 422), r.text
        assert str(tmp_path) not in r.text and "Traceback" not in r.text
        assert "error" in r.json()


# ---- serve bind policy --------------------------------------------------------
def _cfg(tmp_path: Path, extra: str = "") -> Path:
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        f"root: ws\nfeature_repo: {(REPO / 'feature_repo').as_posix()}\n{extra}", encoding="utf-8"
    )
    return cfg


def test_serve_refuses_non_local_bind_without_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(uvicorn, "run", lambda _app, **kw: calls.append(kw))
    monkeypatch.delenv("FEATUREOPS_TEST_TOKEN", raising=False)
    _register_subcommands()
    runner = CliRunner()
    cfg = _cfg(tmp_path, "serving:\n  auth_token_env: FEATUREOPS_TEST_TOKEN\n")
    for host in ("0.0.0.0", "::", "192.168.1.10"):
        res = runner.invoke(app, ["serve", "--host", host, "--config", str(cfg)])
        assert isinstance(res.exception, InvalidInputError), res.output
    assert calls == []
    res = runner.invoke(app, ["serve", "--config", str(cfg)])  # default loopback
    assert res.exit_code == 0 and calls[-1]["host"] == "127.0.0.1"
    monkeypatch.setenv("FEATUREOPS_TEST_TOKEN", TOKEN)
    res = runner.invoke(app, ["serve", "--host", "0.0.0.0", "--config", str(cfg)])
    assert res.exit_code == 0 and calls[-1]["host"] == "0.0.0.0" and calls[-1]["workers"] == 1
    assert TOKEN not in res.output


# ---- repository hygiene check ------------------------------------------------
def _precommit() -> Any:
    spec = importlib.util.spec_from_file_location(
        "precommit_check", REPO / "scripts" / "precommit_check.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_precommit_scanner_flags_private_paths_and_secrets() -> None:
    mod = _precommit()
    # samples are assembled at runtime so this file never matches itself
    samples = [
        "C:" + "\\Users\\" + "someone\\project",
        "/home/" + "alice/" + "x",
        "/Users/" + "bob/" + "x",
        "-----BEGIN " + "RSA PRIVATE KEY-----",
        "gh" + "p_" + "A" * 36,
        "AKIA" + "B" * 16,
    ]
    for s in samples:
        assert mod.first_private_match("ok\n" + s) == 2, s
    assert mod.first_private_match("results/demo/report.md and C:/data relative") is None
