"""Persist one immutable R18 queue pinned to the verified R17 publication."""

import json
import tempfile
from pathlib import Path

from oddsjam_ev.analysis import research_queue, review_ranking
from oddsjam_ev.dashboard.artifacts import load_published_run, within
from oddsjam_ev.io.broad_discovery import _digest, _pinned_brief, load_broad_discovery
from oddsjam_ev.io.manifests import verify_bytes, write_json, writer_lock
from oddsjam_ev.io.source_csv import fingerprint


def _upstream(manifest):
    return {
        "publication_id": manifest["publication_id"],
        "manifest_fingerprint": fingerprint(manifest),
        "results_sha256": manifest["results_sha256"],
        "brief_version_id": manifest["specification"]["brief_version_id"],
    }


def load_research_queue(path, run, broad_path):
    """Verify exact upstream family and complete queue/alternative ledger before display."""
    manifest = json.loads(within(path, path / "manifest.json").read_text(encoding="utf-8"))
    spec = manifest["specification"]
    upstream = load_broad_discovery(broad_path, run)
    if (
        spec["contract_version"] != 1
        or fingerprint(spec) != manifest["publication_id"]
        or spec["run_id"] != run.result["run_id"]
        or spec["broad_discovery"] != _upstream(upstream["manifest"])
    ):
        raise ValueError("Queue publication and report or broad family do not match.")
    result = json.loads(verify_bytes(within(path, path / "queue.json"), manifest["queue_sha256"]))
    rules = {row["candidate_id"]: row for row in upstream["rules"]}
    rows = result["rows"]
    ids = {row["candidate_id"] for row in rows}
    selected = result["selected"]
    slots = result["capacity"]["slots"]
    if (
        ids != set(rules)
        or len(ids) != len(rows)
        or len(selected) != len(set(selected))
        or not set(selected) <= ids
        or selected != [row["candidate_id"] for row in rows if not row["reasons"]]
        or not 0 <= len(selected) <= slots <= 3
        or result["capacity"]["unfilled"] != slots - len(selected)
        or result["family"] != upstream["audit"]["family_id"]
        or result["correction_family"] != upstream["audit"]["correction_family_id"]
        or result["hypothesis_count"] != upstream["audit"]["hypothesis_count"]
    ):
        raise ValueError("Incomplete queue evidence or family mismatch.")
    for row in rows:
        ident = row["candidate_id"]
        source = {
            "publication_id": spec["broad_discovery"]["publication_id"],
            "candidate_id": ident,
        }
        if row["branches"] != rules[ident]["branches"] or any(
            card["source"] != source
            or card["guidance_id"]
            != fingerprint(
                {
                    key: value
                    for key, value in card.items()
                    if key not in {"guidance_id", "historical_manual_effect"}
                }
            )
            for card in row["guidance"]
        ):
            raise ValueError("Queue guidance lineage mismatch.")
    return {"manifest": manifest, **result}


def publish_research_queue(report_root, run_id, broad_path, output_root, raw, *, brief_pin=None):
    """Publish deterministic offline selection and guidance without changing upstream results."""
    config = research_queue.normalize_queue_policy(raw)
    report_root, broad_path, output_root = (
        Path(path).resolve() for path in (report_root, broad_path, output_root)
    )
    if any(output_root.is_relative_to(root) for root in (report_root, broad_path)):
        raise ValueError("Use an output root outside the source publications.")
    run = load_published_run(report_root, run_id)
    upstream = load_broad_discovery(broad_path, run)
    source = _upstream(upstream["manifest"])
    brief = _pinned_brief(run, brief_pin)
    if brief is not None and brief["version_id"] != source["brief_version_id"]:
        raise ValueError("Queue preferences must come from the exact brief version pinned in R17.")
    spec = {
        "contract_version": 1,
        "run_id": run_id,
        "broad_discovery": source,
        "capacity_brief_version_id": brief["version_id"] if brief else None,
        "policy": config,
        "code_sha256": {
            path.name: _digest(path)
            for path in (
                Path(__file__),
                Path(research_queue.__file__),
                Path(review_ranking.__file__),
            )
        },
    }
    ident = fingerprint(spec)
    result = research_queue.build_research_queue(
        upstream,
        run.tables["sizing_diagnostics"]["candidate_diagnostics"],
        config,
        brief["intent"] if brief is not None else None,
    )
    with writer_lock(output_root):
        destination = output_root / ident
        if destination.exists():
            existing = load_research_queue(destination, run, broad_path)
            existing.pop("manifest")
            if existing != result:
                raise ValueError("Research queue replay mismatch.")
            return destination
        with tempfile.TemporaryDirectory(prefix=".stage-", dir=output_root) as temporary:
            stage = Path(temporary)
            write_json(stage / "queue.json", result)
            write_json(
                stage / "manifest.json",
                {
                    "publication_id": ident,
                    "specification": spec,
                    "queue_sha256": _digest(stage / "queue.json"),
                },
            )
            load_research_queue(stage, run, broad_path)
            stage.rename(destination)
    return destination
