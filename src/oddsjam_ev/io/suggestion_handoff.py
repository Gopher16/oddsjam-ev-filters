"""Bind one current suggestion to the existing prospective paper workflow."""

import json
from pathlib import Path

from oddsjam_ev.analysis.compound_predicates import normalize_branches
from oddsjam_ev.analysis.experiment_config import aware
from oddsjam_ev.io.broad_discovery import _digest
from oddsjam_ev.io.decision_register import read_review_journal
from oddsjam_ev.io.experiment_register import read_experiment_events
from oddsjam_ev.io.manifests import writer_lock
from oddsjam_ev.io.paper_definitions import (
    load_definition_publication,
    read_definitions,
    utc_now,
    verify_configuration_binding,
)
from oddsjam_ev.io.research_suggestions import append_suggestion, current_suggestion
from oddsjam_ev.io.source_csv import fingerprint
from oddsjam_ev.io.within_filter_discovery import load_within_filter_discovery


def _typed_terms(branch):
    return [
        {
            "dimension": dimension,
            "operator": operator,
            **(
                {"value": value}
                if operator == "=="
                else {"endpoint": value, "units": "percentage_points"}
            ),
        }
        for dimension, operator, value in branch
    ]


def verify_handoff(evidence, definition, discovery, configuration):
    """Confirm exact observational membership, predicate and supported baseline."""
    rule = evidence["rule"]
    source = definition["source"]
    protocol = definition["protocol"]
    if not evidence["review"]["selected"]:
        raise ValueError("This proposal needs more research before definition handoff.")
    if len(rule["branches"]) != 1 or protocol["design"] != "subgroup_tracking":
        raise ValueError("The prospective definition requires an exact supported AND rule.")
    historical = normalize_branches([source["exact_predicate"]])
    proposed = normalize_branches([_typed_terms(rule["branches"][0])])
    if (
        historical != proposed
        or rule["product"] != source["product"]
        or rule["execution_status"] != source["historical_funding"]
        or rule["filter_id"] is not None
        and rule["filter_id"] != source["filter_id"]
    ):
        raise ValueError("Definition and suggestion have different rule or economic scope.")
    if (
        not protocol.get("configuration_reference")
        or not source.get("filter_id")
        or source.get("baseline_arm") != "unchanged_parent"
        or source.get("trial_arm") != "subgroup"
    ):
        raise ValueError("A supported, configuration-bound parent is required for handoff.")
    family = load_within_filter_discovery(discovery)
    manifest = json.loads((discovery / "manifest.json").read_text())
    spec = manifest["specification"]
    report = evidence["report"]
    digest = _digest(discovery / "manifest.json")
    if (
        manifest["publication_id"] != source["discovery_publication_id"]
        or digest != source["discovery_manifest_sha256"]
        or any(
            report[key] != spec[key] or report[key] != source[key]
            for key in (
                "canonical_bundle_id",
                "atlas_id",
            )
        )
        or spec["input_manifest_sha256"]["canonical"]
        != report["input_manifest_sha256"]["canonical"]
        or spec["input_manifest_sha256"]["diagnostics"]
        != report["input_manifest_sha256"]["sizing_diagnostics"]
    ):
        raise ValueError("Definition, report and discovery evidence do not share the exact source.")
    selected = family["signal_candidates"].loc[lambda f: f.candidate_id.eq(source["candidate_id"])]
    if len(selected) != 1:
        raise ValueError("Definition's configured candidate is absent from its discovery family.")
    actual = selected.iloc[0]
    if (
        actual.parent_id != source["parent_id"]
        or actual.filter_id != source["filter_id"]
        or actual.execution_status != source["historical_funding"]
        or actual["product"] != source["product"]
        or normalize_branches([json.loads(actual.predicate_json)]) != proposed
    ):
        raise ValueError("Definition does not bind the configured discovery candidate.")
    members = family["signal_membership"]
    for ident, key in (
        (source["parent_id"], "parent_membership"),
        (source["candidate_id"], "rule_membership"),
    ):
        if fingerprint(sorted(members.loc[members.scope_id.eq(ident), "bet_id"])) != evidence[key]:
            raise ValueError("The exact recorded parent and matching wagers must agree.")
    verify_configuration_binding(
        protocol,
        source["candidate_id"],
        digest,
        source["prioritization_manifest_sha256"],
        configuration,
    )
    if aware(protocol["planned_start_utc"]) <= aware(utc_now()):
        raise ValueError("Bind the paper definition before its prospective start.")


def link_suggestion(
    root,
    key,
    expected,
    actor,
    rationale,
    *,
    definitions,
    definition_register,
    version_id,
    discovery,
    configuration,
    experiments,
):
    """Record a handoff while keeping proposal approval and study state separate."""
    root, definitions, definition_register, discovery, configuration, experiments = (
        Path(path).resolve()
        for path in (root, definitions, definition_register, discovery, configuration, experiments)
    )
    if root in (definition_register, experiments) or definition_register == experiments:
        raise ValueError("Use separate existing decision, definition and experiment journals.")
    if any(root.is_relative_to(path) for path in (definitions, discovery, configuration)):
        raise ValueError("Keep the review journal outside the source publications.")
    snapshot = load_definition_publication(definitions)
    matches = [row for row in snapshot["events"] if row["version_id"] == version_id]
    if len(matches) != 1:
        raise ValueError("Use an exact published paper definition version.")
    definition = matches[0]
    with writer_lock(root), writer_lock(definition_register), writer_lock(experiments):
        events = read_review_journal(root)
        matching = current_suggestion(events, key, expected)
        if not matching or matching[-1]["action"] != "SAVE":
            raise ValueError("Only the current recorded suggestion can be linked.")
        current = next(
            (
                row
                for row in reversed(read_definitions(definition_register))
                if row["test_key"] == definition["test_key"]
            ),
            None,
        )
        if current != definition:
            raise ValueError("Paper definition publication is stale or differs from the journal.")
        if any(row.get("definition_version_id") == version_id for row in events):
            raise ValueError("Bind the suggestion before proposal approval.")
        existing = read_experiment_events(experiments)
        if any(
            row["kind"] == "REGISTER"
            and row["payload"]["protocol"].get("definition", {}).get("version_id") == version_id
            for row in existing
        ):
            raise ValueError("This definition is already registered as a study.")
        verify_handoff(matching[-1]["payload"], definition, discovery, configuration)
        return append_suggestion(
            root,
            events,
            key,
            matching,
            "LINK",
            {
                "definition_version_id": version_id,
                "definition_publication_id": snapshot["manifest"]["publication_id"],
                "test_key": definition["test_key"],
                "configuration_reference": definition["protocol"]["configuration_reference"],
                "baseline": definition["protocol"]["baseline"],
                "protocol_sha256": fingerprint(definition["protocol"]),
                "discovery_publication_id": definition["source"]["discovery_publication_id"],
                "definition_register_path": str(definition_register),
            },
            actor,
            rationale,
        )
