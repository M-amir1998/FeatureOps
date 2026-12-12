"""Local CI: the Jenkinsfile's stages, runnable without a Jenkins controller.

    uv run python scripts/ci.py                  # required stages, in Jenkins order
    uv run python scripts/ci.py --stage mypy     # one stage (what each Jenkins stage calls)
    uv run python scripts/ci.py --all            # required and optional stages
    uv run python scripts/ci.py --list

Every Jenkins stage runs ``scripts/ci.py --stage <name>``, so local CI and
Jenkins cannot drift apart (``tests/unit/test_ci_script.py`` checks that each
stage the Jenkinsfile names exists here). Reports go to ``reports/`` (JUnit
XML, the demo summary, gate, package and scan results, ``ci-summary.json``).
A stage whose tool or service is unavailable reports SKIP with the reason; a
stage never reports PASS for work that did not run.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
JUNIT = REPORTS / "junit"
CI_CONFIG = "configs/ci.yaml"
IMAGE_TAG = "featureops:ci"
NO_TESTS_COLLECTED = 5  # pytest exit code
FORBIDDEN_IN_DIST = {".parquet", ".db", ".sqlite", ".duckdb", ".joblib", ".pkl", ".pickle", ".env"}
STRONG_COPYLEFT = re.compile(r"\b(?<!L)A?GPL\b|GNU (Affero )?General Public", re.IGNORECASE)


@dataclass(frozen=True)
class Outcome:
    status: str  # "pass" | "fail" | "skip"
    note: str = ""


@dataclass(frozen=True)
class Stage:
    run: Callable[[], Outcome]
    required: bool
    help: str


def sh(*cmd: str, stdout: Path | None = None, env: dict[str, str] | None = None) -> int:
    print("$", " ".join(cmd), flush=True)
    if stdout is None:
        return subprocess.run(cmd, cwd=ROOT, env=env, check=False).returncode
    stdout.parent.mkdir(parents=True, exist_ok=True)
    with stdout.open("wb") as fh:
        return subprocess.run(cmd, cwd=ROOT, env=env, stdout=fh, check=False).returncode


def run_all(*cmds: tuple[str, ...]) -> Outcome:
    for cmd in cmds:
        rc = sh(*cmd)
        if rc != 0:
            return Outcome("fail", f"`{' '.join(cmd)}` exited {rc}")
    return Outcome("pass")


def pytest(report: str, *args: str) -> Outcome:
    JUNIT.mkdir(parents=True, exist_ok=True)
    rc = sh("uv", "run", "pytest", "-q", f"--junitxml={JUNIT / (report + '.xml')}", *args)
    return Outcome("pass") if rc == 0 else Outcome("fail", f"pytest exited {rc}")


# --- required stages ---------------------------------------------------------


def toolchain() -> Outcome:
    # UV_FROZEN would reduce `uv lock --check` to a validity check; drop it here.
    env = {k: v for k, v in os.environ.items() if k != "UV_FROZEN"}
    if sh("uv", "--version") or sh("uv", "lock", "--check", env=env):
        return Outcome("fail", "uv missing, or uv.lock is out of date with pyproject.toml")
    return run_all(("uv", "sync", "--frozen"))


def fmt() -> Outcome:
    return run_all(("uv", "run", "ruff", "format", "--check", "src", "tests", "scripts"))


def lint() -> Outcome:
    return run_all(("uv", "run", "ruff", "check", "src", "tests", "scripts"))


def typecheck() -> Outcome:
    return run_all(("uv", "run", "mypy"))


def tests_core() -> Outcome:
    return pytest("core", "tests/unit", "tests/oracle", "tests/security")


def tests_integration() -> Outcome:
    return pytest("integration", "tests/integration", "tests/reliability")


def demo() -> Outcome:
    fo = ("uv", "run", "featureops")
    cfg = ("--config", CI_CONFIG)
    if sh(*fo, "demo", "run", "--reset", "--json", *cfg, stdout=REPORTS / "demo.json"):
        return Outcome("fail", "demo run failed")
    if sh(*fo, "verify", "--json", *cfg, stdout=REPORTS / "verify.json"):
        return Outcome("fail", "integrity verification of the demo workspace failed")
    return pytest("e2e", "-m", "e2e", "tests/e2e")


def check_demo_gates(summary: dict[str, Any]) -> list[str]:
    """Invariants the deterministic end-to-end demo must satisfy; returns violations."""
    failures: list[str] = []

    def need(ok: bool, what: str) -> None:
        if not ok:
            failures.append(what)

    need(summary.get("synthetic_data") is True, "summary is not labelled synthetic")
    audit = summary.get("dataset", {}).get("audit", {})
    need(audit.get("passed") is True, "training dataset leakage audit did not pass")
    need(
        audit.get("oracle_recheck", {}).get("mismatches") == 0,
        "independent oracle recheck of the training dataset found mismatches",
    )
    controls = summary.get("negative_controls", {})
    need(bool(controls), "no leakage negative controls ran")
    for name, control in controls.items():
        need(control.get("audit_passed") is False, f"leaky control {name} passed the audit")
    parity = summary.get("parity_g1", {})
    need(
        parity.get("passed") is True and parity.get("mismatches") == 0,
        "offline/online parity at the materialization cutoff failed",
    )
    need(summary.get("gates_b1", {}).get("passed") is True, "release gates failed for bundle B1")
    rollback = summary.get("model_rollback", {})
    active = rollback.get("active_after_rollback")
    need(
        active is not None
        and rollback.get("served_after_rollback") == active
        and rollback.get("served_after_promote") != active,
        "model rollback did not restore the previous bundle",
    )
    drill = summary.get("online_rollback_drill", {})
    need(
        drill.get("prediction_after_rollback_to_g1") not in (None, "served"),
        "serving accepted features older than their TTL after an online rollback",
    )
    need(
        summary.get("lineage_b1", {}).get("problems", ["missing"]) == [],
        "lineage of bundle B1 is incomplete",
    )
    monitoring = summary.get("monitoring", {})
    need(
        monitoring.get("control_g1", {}).get("status") == "ok",
        "monitoring raised alerts on the no-shift control",
    )
    need(
        monitoring.get("drift_report", {}).get("status") == "alert",
        "monitoring missed the injected drift",
    )
    return failures


def gates() -> Outcome:
    path = REPORTS / "demo.json"
    if not path.is_file():
        return Outcome("fail", "reports/demo.json missing: run the demo stage first")
    failures = check_demo_gates(json.loads(path.read_text(encoding="utf-8")))
    _write_json("gates.json", {"passed": not failures, "failures": failures})
    if failures:
        return Outcome("fail", "; ".join(failures))
    return Outcome("pass", "leakage, parity, release-gate, rollback and monitoring invariants hold")


def package() -> Outcome:
    """Build, inspect, install into a clean venv (locked versions) and run the demo from it."""
    with tempfile.TemporaryDirectory(prefix="featureops-pkg-", ignore_cleanup_errors=True) as t:
        tmp = Path(t)
        if sh("uv", "build", "--out-dir", str(tmp / "dist")):
            return Outcome("fail", "uv build failed")
        wheels = sorted((tmp / "dist").glob("featureops-*.whl"))
        sdists = sorted((tmp / "dist").glob("featureops-*.tar.gz"))
        if len(wheels) != 1 or len(sdists) != 1:
            return Outcome("fail", "expected exactly one wheel and one sdist")
        with zipfile.ZipFile(wheels[0]) as zf:
            wheel_names = zf.namelist()
        with tarfile.open(sdists[0]) as tf:
            sdist_names = tf.getnames()
        bad = [n for n in wheel_names + sdist_names if Path(n).suffix.lower() in FORBIDDEN_IN_DIST]
        if bad:
            return Outcome("fail", f"distribution contains data files: {bad[:5]}")
        if "featureops/__init__.py" not in wheel_names:
            return Outcome("fail", "wheel lacks the featureops package")
        venv = tmp / "venv"
        bindir = venv / ("Scripts" if os.name == "nt" else "bin")
        exe = ".exe" if os.name == "nt" else ""
        constraints = tmp / "constraints.txt"
        steps = [
            ("uv", "venv", "--quiet", "--python", f"{sys.version_info[0]}.{sys.version_info[1]}"),
            ("uv", "export", "--frozen", "--no-dev", "--no-emit-project", "--no-hashes"),
            ("uv", "pip", "install", "--quiet", "--python", str(bindir / f"python{exe}")),
        ]
        if sh(*steps[0], str(venv)) or sh(*steps[1], "--output-file", str(constraints)):
            return Outcome("fail", "could not prepare a clean virtualenv")
        if sh(*steps[2], "--constraint", str(constraints), str(wheels[0])):
            return Outcome("fail", "installing the wheel into a clean virtualenv failed")

        def installed_cli(*args: str) -> subprocess.CompletedProcess[str]:
            cmd = [str(bindir / f"featureops{exe}"), *args]
            return subprocess.run(cmd, cwd=tmp, capture_output=True, text=True, check=False)

        version = installed_cli("version")
        installed = version.stdout.strip()
        expected = _project_version()
        if version.returncode != 0 or expected not in installed:
            return Outcome("fail", f"installed CLI reported {installed!r}, expected {expected}")
        # The demo exercises every runtime dependency from the installed wheel,
        # outside the source tree (it caught a missing tzdata dependency).
        cfg = (ROOT / CI_CONFIG).read_text(encoding="utf-8")
        cfg = re.sub(r"^root: .*$", f"root: {(tmp / 'ws').as_posix()}", cfg, flags=re.M)
        repo = (ROOT / "feature_repo").as_posix()
        cfg = re.sub(r"^feature_repo: .*$", f"feature_repo: {repo}", cfg, flags=re.M)
        (tmp / "config.yaml").write_text(cfg, encoding="utf-8")
        demo_run = installed_cli("demo", "run", "--json", "--config", str(tmp / "config.yaml"))
        _write_json(
            "package.json",
            {
                "wheel": wheels[0].name,
                "wheel_bytes": wheels[0].stat().st_size,
                "wheel_files": len(wheel_names),
                "sdist": sdists[0].name,
                "sdist_files": len(sdist_names),
                "installed_version_output": installed,
                "installed_demo_exit_code": demo_run.returncode,
            },
        )
        if demo_run.returncode != 0:
            tail = (demo_run.stderr.strip().splitlines() or ["no output"])[-1][:200]
            return Outcome("fail", f"the installed wheel could not run the demo: {tail}")
        return Outcome("pass", f"{wheels[0].name} installs with locked versions and runs the demo")


def scan() -> Outcome:
    notes: list[str] = []
    if sh(sys.executable, "scripts/precommit_check.py", "--all"):
        return Outcome("fail", "tracked files: forbidden type, oversized file or secret pattern")
    notes.append("tracked-file scan ok")
    gitleaks = shutil.which("gitleaks")
    if gitleaks:
        report = str(REPORTS / "gitleaks.json")
        if sh(gitleaks, "detect", "--no-banner", "--redact", "--report-path", report):
            return Outcome("fail", "gitleaks reported findings (redacted report in reports/)")
        notes.append("gitleaks ok")
    else:
        notes.append("gitleaks not installed: skipped")
    requirements = REPORTS / "requirements-runtime.txt"
    export = (
        "uv",
        "export",
        "--frozen",
        "--no-dev",
        "--no-emit-project",
        "--format",
        "requirements-txt",
        "--output-file",
        str(requirements),
    )
    if sh(*export):
        return Outcome("fail", "uv export of runtime requirements failed")
    audit = dependency_audit(requirements)
    if audit.status == "fail":
        return audit
    notes.append(audit.note)
    copyleft = license_inventory(requirements)
    if copyleft:
        return Outcome("fail", f"strong-copyleft runtime dependencies need review: {copyleft}")
    notes.append("licence inventory ok (reports/licenses.json)")
    return Outcome("pass", "; ".join(notes))


def dependency_audit(requirements: Path) -> Outcome:
    """pip-audit over the locked runtime requirements, when it can be fetched and run."""
    uvx = shutil.which("uvx")
    if uvx is None:
        return Outcome("skip", "pip-audit skipped: uvx not found")
    out = REPORTS / "pip-audit.json"
    out.unlink(missing_ok=True)
    cmd = (uvx, "pip-audit", "--requirement", str(requirements), "--disable-pip")
    sh(*cmd, "--progress-spinner", "off", "--format", "json", "--output", str(out))
    if not out.is_file():
        return Outcome("skip", "pip-audit could not run (offline or unavailable): skipped")
    found = json.loads(out.read_text(encoding="utf-8"))
    vulns = [
        f"{d['name']}=={d['version']}: {v['id']}"
        for d in found.get("dependencies", [])
        for v in d.get("vulns", [])
    ]
    if vulns:
        return Outcome("fail", f"known vulnerabilities: {vulns}")
    return Outcome("pass", f"pip-audit: no known vulnerabilities in {len(found['dependencies'])}")


def license_inventory(requirements: Path) -> list[str]:
    """Record each runtime dependency's declared licence; return strong-copyleft ones."""
    from importlib import metadata

    pinned = re.findall(r"^([A-Za-z0-9_.-]+)==", requirements.read_text("utf-8"), flags=re.M)
    rows: list[dict[str, str]] = []
    for name in sorted(set(pinned), key=str.lower):
        try:
            meta = metadata.metadata(name)
        except metadata.PackageNotFoundError:
            rows.append({"name": name, "license": "not installed on this platform"})
            continue
        classifiers = [c.split("::")[-1].strip() for c in meta.get_all("Classifier") or []]
        classified = "; ".join(c for c in classifiers if "License" in c)
        raw = (meta.get("License") or "").strip()
        short = raw if raw and "\n" not in raw and len(raw) <= 80 else ""  # not a full text
        licence = meta.get("License-Expression") or short or classified or raw[:80] or "unknown"
        rows.append({"name": name, "license": licence})
    _write_json("licenses.json", rows)
    return [r["name"] for r in rows if STRONG_COPYLEFT.search(r["license"])]


# --- optional stages ---------------------------------------------------------


def services() -> Outcome:
    JUNIT.mkdir(parents=True, exist_ok=True)
    rc = sh("uv", "run", "pytest", "-q", "-m", "service", f"--junitxml={JUNIT / 'service.xml'}")
    if rc == NO_TESTS_COLLECTED:
        return Outcome(
            "skip", "no service-profile tests: Redis/MLflow adapters are roadmap (docs/roadmap.md)"
        )
    return Outcome("pass") if rc == 0 else Outcome("fail", f"pytest exited {rc}")


def airflow() -> Outcome:
    return Outcome("skip", "the Airflow adapter is not implemented (docs/roadmap.md, milestone 14)")


def bench() -> Outcome:
    out = str(REPORTS / "bench")
    cmd = ("uv", "run", "featureops", "bench", "run", "--profile", "small", "--repeats", "3")
    return run_all((*cmd, "--out", out, "--config", CI_CONFIG))


def image() -> Outcome:
    docker = shutil.which("docker")
    if docker is None:
        return Outcome("skip", "docker CLI not installed")
    if subprocess.run([docker, "info"], capture_output=True, check=False).returncode != 0:
        return Outcome("skip", "docker daemon not running")
    if sh(docker, "build", "--tag", IMAGE_TAG, "."):
        return Outcome("fail", "docker build failed")
    if sh(docker, "run", "--rm", IMAGE_TAG, "version"):
        return Outcome("fail", "the image cannot run the CLI")
    env = dict(os.environ)
    # Jenkins binds FEATUREOPS_API_TOKEN from credentials; locally a throwaway one.
    env.setdefault("FEATUREOPS_API_TOKEN", secrets.token_urlsafe(32))
    run = (docker, "run", "--detach", "--rm", "--read-only", "--tmpfs", "/tmp")
    proc = subprocess.run(
        [*run, "--env", "FEATUREOPS_API_TOKEN", IMAGE_TAG],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return Outcome("fail", "the API container did not start")
    container = proc.stdout.strip()
    probe = (
        "import urllib.request as u; "
        "assert u.urlopen('http://127.0.0.1:8765/healthz', timeout=3).status == 200"
    )
    try:
        for _ in range(30):
            if sh(docker, "exec", container, "python", "-c", probe) == 0:
                return Outcome("pass", "image builds; non-root API container answers /healthz")
            time.sleep(1)
        return Outcome("fail", "API container never answered /healthz")
    finally:
        sh(docker, "stop", container)


MD_LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)[^)]*\)")
HTML_SRC = re.compile(r"""(?:src|href)=["']([^"']+)["']""")


def docs() -> Outcome:
    """Relative links and images in README/docs resolve; asset manifest entries exist."""
    files = [ROOT / n for n in ("README.md", "SECURITY.md", "CONTRIBUTING.md", "CHANGELOG.md")]
    files = [f for f in files if f.is_file()] + sorted((ROOT / "docs").rglob("*.md"))
    broken: list[str] = []
    for f in files:
        text = re.sub(r"```.*?```", "", f.read_text(encoding="utf-8"), flags=re.S)
        for target in MD_LINK.findall(text) + HTML_SRC.findall(text):
            if target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            path = target.split("#", 1)[0]
            if path and not (f.parent / path).exists():
                broken.append(f"{f.relative_to(ROOT).as_posix()} -> {target}")
    manifest = ROOT / "docs" / "assets" / "manifest.json"
    if manifest.is_file():
        for entry in json.loads(manifest.read_text(encoding="utf-8")).get("assets", []):
            if not (ROOT / entry["file"]).is_file():
                broken.append(f"docs/assets/manifest.json -> {entry['file']}")
    if broken:
        return Outcome("fail", f"broken links: {broken}")
    return Outcome("pass", f"{len(files)} documents, all relative links resolve")


STAGES: dict[str, Stage] = {
    "toolchain": Stage(toolchain, True, "uv present, lockfile consistent, frozen sync"),
    "format": Stage(fmt, True, "ruff format --check"),
    "lint": Stage(lint, True, "ruff check"),
    "typecheck": Stage(typecheck, True, "mypy --strict"),
    "tests-core": Stage(tests_core, True, "unit, property, oracle and security tests"),
    "tests-integration": Stage(
        tests_integration, True, "integration, failure-injection and recovery tests"
    ),
    "demo": Stage(demo, True, "deterministic CPU end-to-end demo, integrity verify, e2e tests"),
    "gates": Stage(gates, True, "leakage, parity, release-gate, rollback, monitoring invariants"),
    "package": Stage(package, True, "build sdist and wheel, inspect, install into a clean venv"),
    "scan": Stage(scan, True, "secret/private-path scan, gitleaks, pip-audit, licences"),
    "services": Stage(services, False, "service-profile adapter tests (RUN_SERVICE_TESTS)"),
    "airflow": Stage(airflow, False, "Airflow DAG tests (RUN_AIRFLOW_TESTS)"),
    "bench": Stage(bench, False, "small benchmark profile (RUN_BENCHMARKS)"),
    "image": Stage(image, False, "Docker image build and container smoke test (BUILD_IMAGE)"),
    "docs": Stage(docs, False, "documentation link and asset checks (RENDER_DOCS)"),
}


def _project_version() -> str:
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(r'^version = "([^"]+)"', text, flags=re.M)
    return match.group(1) if match else "?"


def _write_json(name: str, data: Any) -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / name).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _git(*args: str) -> str:
    proc = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False)
    return proc.stdout.strip()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--stage", action="append", choices=list(STAGES), help="repeatable")
    parser.add_argument("--all", action="store_true", help="also run the optional stages")
    parser.add_argument("--list", action="store_true", help="list stages and exit")
    args = parser.parse_args(argv)
    if args.list:
        for name, stage in STAGES.items():
            print(f"{name:18} {'required' if stage.required else 'optional'}  {stage.help}")
        return 0
    names = args.stage or [n for n, s in STAGES.items() if s.required or args.all]
    summary_path = REPORTS / "ci-summary.json"
    previous: dict[str, Any] = {}
    if args.stage and summary_path.is_file():  # Jenkins runs one stage per process
        previous = {r["stage"]: r for r in json.loads(summary_path.read_text("utf-8"))["stages"]}
    results: dict[str, Any] = dict(previous)
    failed = False
    for name in names:
        stage = STAGES[name]
        print(f"\n== {name}: {stage.help}", flush=True)
        start = time.monotonic()
        try:
            outcome = stage.run()
        except Exception as exc:  # report the failure; never hide it
            outcome = Outcome("fail", f"{type(exc).__name__}: {exc}")
        seconds = round(time.monotonic() - start, 1)
        results[name] = {"stage": name, "status": outcome.status, "seconds": seconds}
        results[name]["note"] = outcome.note
        print(f"== {name}: {outcome.status.upper()} ({seconds}s) {outcome.note}", flush=True)
        if outcome.status == "fail":
            failed = True
            break
    _write_json(
        "ci-summary.json",
        {
            "commit": _git("rev-parse", "HEAD"),
            "dirty": bool(_git("status", "--porcelain")),
            "stages": list(results.values()),
        },
    )
    print("\nSummary:")
    for r in results.values():
        print(f"  {r['stage']:18} {r['status'].upper():5} {r['seconds']:7.1f}s  {r['note']}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
