"""Verified workspace attachments, confined to the selected report and trusted root."""

import json
from pathlib import Path

from oddsjam_ev.dashboard.artifacts import _digest, _require, within
from oddsjam_ev.dashboard.evidence import fingerprint_manifest
from oddsjam_ev.io.manifests import verify_bytes
from oddsjam_ev.io.review_queues import load_review_queues
from oddsjam_ev.io.visual_diagnostics import load_visual_diagnostics


def load_workspace(run, cfg, evidence, decisions, cached=None):
    """Load queues and charts pinned to a verified report or explicitly linked to it.

    Parameters
    ----------
    run, cfg : PublishedRun, DashboardConfig
        Selected verified research and trusted publication links.
    evidence, decisions : dict or None
        Matching verified inference and configuration evidence.
    cached : dict or None
        Session-local cache, reused only after its content hashes are verified.

    Returns
    -------
    dict or None
        Complete workspace or explicit unavailable state; no fallback research.
    """
    if "queues" in run.tables:
        _require(evidence is not None and decisions is not None)
        workspace = load_visual_workspace(run)
        _require(workspace is not None)
        manifests = workspace["manifests"]
        manifests["queues"] = run.manifests["queues"]
        _verify_queue_inputs(
            manifests, run.result["outputs"]["visuals"]["manifest_sha256"], evidence, decisions
        )
        return {**workspace, "queues": run.tables["queues"]}

    links = cfg.workspace_publications.get(run.result["run_id"])
    if links is None:
        return None
    _require(evidence is not None and decisions is not None)
    root = Path(cfg.evidence_root).resolve()
    paths = {k: within(root, root / v) for k, v in links.items()}
    key = (
        str(root),
        run.result["run_id"],
        tuple(sorted((k, str(p)) for k, p in paths.items())),
        fingerprint_manifest(decisions["manifest"]),
        tuple(
            fingerprint_manifest(evidence["manifests"][s]) for s in ("discovery", "prioritization")
        ),
    )
    if cached is not None and cached.get("cache_key") == key:
        for path, digest in cached["expected_files"].items():
            verify_bytes(within(root, path), digest)
        return cached
    manifests, expected = {}, {}
    for name, path in paths.items():
        mp = within(root, path / "manifest.json")
        manifests[name] = json.loads(mp.read_text())
        expected[mp] = _digest(mp)
        for file, digest in manifests[name]["output_sha256"].items():
            _require(Path(file).name == file)
            expected[within(root, path / file)] = digest
    _verify_visual_lineage(run, manifests["visuals"])
    _verify_queue_inputs(
        manifests, expected[paths["visuals"] / "manifest.json"], evidence, decisions
    )
    return {
        "queues": load_review_queues(paths["queues"]),
        "visuals": load_visual_diagnostics(paths["visuals"]),
        "manifests": manifests,
        "expected_files": expected,
        "cache_key": key,
    }


def _verify_queue_inputs(manifests, visual_hash, evidence, decisions):
    q = manifests["queues"]["specification"]
    _require(q["input_publication_ids"]["visuals"] == manifests["visuals"]["publication_id"])
    _require(q["input_manifest_sha256"]["visuals"] == visual_hash)
    for stage in ("discovery", "prioritization", "decisions"):
        manifest = decisions["manifest"] if stage == "decisions" else evidence["manifests"][stage]
        _require(q["input_publication_ids"][stage] == manifest["publication_id"])
        _require(q["input_manifest_sha256"][stage] == fingerprint_manifest(manifest))


def _verify_visual_lineage(run, manifest):
    v = manifest["specification"]
    for stage in ("canonical", "atlas"):
        _require(
            v["source_manifest_sha256"][stage] == run.result["outputs"][stage]["manifest_sha256"]
        )
    _require(v["canonical_bundle_id"] == run.manifests["canonical"]["bundle_id"])
    _require(v["atlas_id"] == run.manifests["atlas"]["atlas_id"])


def load_visual_workspace(run):
    if "visuals" not in run.tables:
        return None
    manifest = run.manifests["visuals"]
    _verify_visual_lineage(run, manifest)
    return {"visuals": run.tables["visuals"], "manifests": {"visuals": manifest}}
