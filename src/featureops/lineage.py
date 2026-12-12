"""Lineage graph from registry manifests.

source snapshot -> feature set version -> training dataset -> training run
-> model bundle -> deployment; snapshot + feature set -> online generation.

Lineage records identities and provenance under a trusted single-writer
system. Content digests make accidental mix-ups detectable; they do not
prove that a computation was semantically correct.
"""

from __future__ import annotations

from typing import Any

from featureops.hashing import file_sha256
from featureops.platform import Platform

PREFIX_KIND = {
    "snap": "snapshot",
    "ds": "dataset",
    "run": "training_run",
    "bnd": "bundle",
    "gen": "generation",
    "seg": "segment",
}


def _kind_of(obj_id: str) -> str:
    if "@v" in obj_id:
        return "feature_set"
    prefix = obj_id.split("_", 1)[0]
    if prefix not in PREFIX_KIND:
        raise ValueError(f"cannot infer object kind from id {obj_id!r}")
    return PREFIX_KIND[prefix]


def lineage_graph(p: Platform, obj_id: str) -> dict[str, Any]:
    nodes: dict[str, dict[str, Any]] = {}
    edges: list[tuple[str, str, str]] = []
    problems: list[str] = []

    def node(kind: str, oid: str, **attrs: Any) -> None:
        nodes.setdefault(oid, {"id": oid, "kind": kind, **attrs})

    def visit(oid: str) -> None:
        if oid in nodes:
            return
        kind = _kind_of(oid)
        obj = p.registry.find_object(kind, oid)
        if obj is None:
            node(kind, oid, missing=True)
            problems.append(f"{kind} {oid} not in registry")
            return
        m = obj.manifest
        if kind == "snapshot":
            node(
                kind,
                oid,
                source=m["source_id"],
                rows=m["row_count"],
                max_available_at=m["max_available_at"],
            )
            if m.get("parent_snapshot_id"):
                edges.append((m["parent_snapshot_id"], oid, "parent_of"))
                node("snapshot", m["parent_snapshot_id"])
            for f in [f for s in m["segments"] for f in s["files"]]:
                path = p.ws.resolve(f["path"])
                if not path.is_file():
                    problems.append(f"snapshot file missing: {f['path']}")
        elif kind == "feature_set":
            node(kind, oid, fingerprint=m["fingerprint"][:16])
        elif kind == "dataset":
            node(
                kind, oid, rows=m["rows"], dataset_kind=m["kind"], audit_passed=m["audit"]["passed"]
            )
            visit(m["snapshot_id"])
            visit(m["feature_set"])
            edges.extend([(m["snapshot_id"], oid, "input_to"), (m["feature_set"], oid, "defines")])
            path = p.ws.resolve(m["path"])
            if not path.is_file() or file_sha256(path) != m["sha256"]:
                problems.append(f"dataset artifact missing or modified: {m['path']}")
        elif kind == "training_run":
            node(kind, oid, model=m["selected_model"], test_pr_auc=m["test"]["pr_auc"])
            visit(m["dataset_id"])
            edges.append((m["dataset_id"], oid, "trained_on"))
        elif kind == "bundle":
            node(kind, oid, status=p.registry.get_status("bundle", oid), model=m["model_name"])
            visit(m["run_id"])
            edges.append((m["run_id"], oid, "packaged_as"))
            path = p.ws.resolve(m["model_path"])
            if not path.is_file() or file_sha256(path) != m["model_sha256"]:
                problems.append(f"bundle model missing or modified: {m['model_path']}")
        elif kind == "generation":
            node(
                kind,
                oid,
                as_of=m["as_of"],
                rows=m.get("row_count"),
                status=p.registry.get_status("generation", oid),
            )
            visit(m["snapshot_id"])
            visit(m["feature_set_version"])
            edges.extend(
                [
                    (m["snapshot_id"], oid, "materialized_into"),
                    (m["feature_set_version"], oid, "defines"),
                ]
            )

    visit(obj_id)
    deployment = p.registry.get_pointer("deployment:default")
    if deployment is not None and deployment.value in nodes:
        nodes["deployment:default"] = {
            "id": "deployment:default",
            "kind": "deployment",
            "seq": deployment.seq,
        }
        edges.append((deployment.value, "deployment:default", "active_in"))
        gen = p.online.current(str(deployment.detail.get("feature_set")))
        if gen is not None:
            visit(gen.generation_id)
            edges.append((gen.generation_id, "deployment:default", "serves_features_for"))
    return {
        "root": obj_id,
        "nodes": list(nodes.values()),
        "edges": [{"from": a, "to": b, "relation": r} for a, b, r in edges],
        "problems": problems,
    }


def to_mermaid(graph: dict[str, Any]) -> str:
    def nid(x: str) -> str:
        return "n_" + "".join(c if c.isalnum() else "_" for c in x)

    lines = ["flowchart LR"]
    for n in graph["nodes"]:
        label = f"{n['kind']}<br/>{n['id']}"
        lines.append(f'  {nid(n["id"])}["{label}"]')
    for e in graph["edges"]:
        lines.append(f"  {nid(e['from'])} -->|{e['relation']}| {nid(e['to'])}")
    return "\n".join(lines) + "\n"
