"""Publish and load immutable R17 results pinned to a verified research report."""

import hashlib
import json
import platform
import tempfile
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import scipy

from oddsjam_ev.analysis.broad_discovery import INFERENCE, build_broad_discovery, normalize_policy
from oddsjam_ev.analysis.sizing_diagnostics import SizingDiagnosticsConfig
from oddsjam_ev.dashboard.artifacts import ID, load_published_run, within
from oddsjam_ev.io.manifests import verify_bytes, write_json, writer_lock
from oddsjam_ev.io.research_briefs import load_brief
from oddsjam_ev.io.source_csv import fingerprint

STAGES = ("canonical", "atlas", "sizing_diagnostics")


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _encode_scalar(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Unsupported publication value {type(value).__name__}.")


def _report_source(run):
    outputs = run.result["outputs"]
    if not set(STAGES) <= outputs.keys():
        raise ValueError("Choose a verified report with sizing diagnostics.")
    return {
        "run_id": run.result["run_id"],
        "manifest_sha256": {stage: outputs[stage]["manifest_sha256"] for stage in STAGES},
    }


def _pinned_brief(run, pin):
    if pin is None:
        return None
    root, brief_id, version_id = pin
    if not ID.fullmatch(version_id):
        raise ValueError("Provide the exact brief version ID.")
    brief = next((v for v in load_brief(root, brief_id) if v["version_id"] == version_id), None)
    if brief is None:
        raise ValueError("Pinned brief version is unavailable.")
    canonical = run.manifests["canonical"]
    spec = run.result["specification"]
    if brief["source"] != {
        "run_id": run.result["run_id"],
        "snapshot_id": spec["snapshot_id"],
        "canonical_id": canonical["bundle_id"],
        "filter_registry_id": fingerprint(canonical["specification"]["filter_registry"]),
        "as_of": spec["as_of"],
    }:
        raise ValueError("Brief and publication must use the same verified report.")
    return brief


def load_broad_discovery(path: Path, run) -> dict:
    """Verify the publication identity, source and complete corrected family."""
    manifest = json.loads(within(path, path / "manifest.json").read_text(encoding="utf-8"))
    spec = manifest["specification"]
    if (
        spec["contract_version"] != 1
        or fingerprint(spec) != manifest["publication_id"]
        or spec["source"] != _report_source(run)
    ):
        raise ValueError("Broad discovery publication and report do not match.")
    payload = json.loads(
        verify_bytes(within(path, path / "results.json"), manifest["results_sha256"])
    )
    rules = {row["candidate_id"] for row in payload["rules"]}
    tests = {
        (row["signal_candidate_id"], row["measure"], row["direction"])
        for row in payload["hypotheses"]
    }
    expected = {
        (rule, measure, direction)
        for rule in rules
        for measure in ("weighted", "equal_stake")
        for direction in ("positive", "negative")
    }
    if (
        len(rules) != len(payload["rules"])
        or len(rules) != len(spec["policy"]["rules"])
        or len(payload["hypotheses"]) != len(expected)
        or tests != expected
        or {row["candidate_id"] for row in payload["statistics"]} != rules
        or len(payload["statistics"]) != len(rules)
    ):
        raise ValueError("Incomplete broad discovery family.")
    return {"manifest": manifest, **payload}


def publish_broad_discovery(report_root, run_id, output_root, raw_policy, *, brief_pin=None):
    """Build one explicit immutable family and leave verified source artifacts intact."""
    policy = normalize_policy(raw_policy)
    report_root, output_root = Path(report_root).resolve(), Path(output_root).resolve()
    if output_root.is_relative_to(report_root):
        raise ValueError("Use a publication root outside the verified report root.")
    run = load_published_run(report_root, run_id)
    source = _report_source(run)
    brief = _pinned_brief(run, brief_pin)
    canonical = run.manifests["canonical"]["specification"]
    known_filters = {record["id"] for record in canonical["filter_registry"]["filters"]}
    if any(rule["parent"]["filter_id"] not in known_filters | {None} for rule in policy["rules"]):
        raise ValueError("Use a saved-filter ID in the pinned canonical registry.")
    sizing_policy = run.manifests["sizing_diagnostics"]["specification"]["policy"]
    analysis = Path(__file__).parents[1] / "analysis"
    files = [
        Path(__file__),
        *(
            analysis / (name + ".py")
            for name in (
                "broad_discovery",
                "compound_predicates",
                "continuous_ev",
                "multidimensional_config",
                "multidimensional_discovery",
                "multiple_testing",
                "paired_comparison",
                "prioritization_config",
                "signal_prioritization",
                "sizing_diagnostics",
            )
        ),
    ]
    spec = {
        "contract_version": 1,
        "source": source,
        "policy": policy,
        "inference": asdict(INFERENCE),
        "sizing_policy": sizing_policy,
        "brief_version_id": brief["version_id"] if brief else None,
        "code_sha256": {p.parent.name + "/" + p.name: _digest(p) for p in files},
        "runtime": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
    }
    ident = fingerprint(spec)
    built = build_broad_discovery(
        run.tables["canonical"],
        run.tables["atlas"]["wager_dimensions"],
        run.tables["sizing_diagnostics"]["candidate_diagnostics"],
        policy,
        SizingDiagnosticsConfig(**sizing_policy),
        spec,
        brief,
    )
    # Normalize unavailable numerical results without rounding finite JSON values.
    payload = json.loads(json.dumps(built, default=_encode_scalar), parse_constant=lambda _: None)
    with writer_lock(output_root):
        destination = output_root / ident
        if destination.exists():
            previous = load_broad_discovery(destination, run)
            previous.pop("manifest")
            if previous != payload:
                raise ValueError("Broad discovery replay mismatch.")
            return destination
        with tempfile.TemporaryDirectory(prefix=".stage-", dir=output_root) as temporary:
            stage = Path(temporary)
            write_json(stage / "results.json", payload)
            write_json(
                stage / "manifest.json",
                {
                    "publication_id": ident,
                    "specification": spec,
                    "results_sha256": _digest(stage / "results.json"),
                },
            )
            load_broad_discovery(stage, run)
            stage.rename(destination)
    return destination
