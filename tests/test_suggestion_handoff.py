"""Verified research-to-paper handoff, stale approvals, and stable study history."""

import copy
import json
from pathlib import Path

import pytest
from test_decision_records import STAMP, configuration, value
from test_paper_definitions import complete
from test_research_queue_publication import publications

from oddsjam_ev.analysis.experiments import replay_experiments
from oddsjam_ev.analysis.multidimensional_config import MultidimensionalConfig
from oddsjam_ev.analysis.prioritization_config import PrioritizationConfig
from oddsjam_ev.io.decision_records import load_decisions, publish_decisions
from oddsjam_ev.io.decision_register import read_review_journal, record_decision
from oddsjam_ev.io.experiment_register import read_experiment_events, register_experiment
from oddsjam_ev.io.paper_definitions import publish_definitions, register_definition
from oddsjam_ev.io.prospective import publish_definition_proposal
from oddsjam_ev.io.recommendations import load_recommendations
from oddsjam_ev.io.research_queue import load_research_queue
from oddsjam_ev.io.research_suggestions import record_suggestion_review, save_suggestion
from oddsjam_ev.io.signal_prioritization import publish_prioritization
from oddsjam_ev.io.suggestion_handoff import link_suggestion, verify_handoff
from oddsjam_ev.io.within_filter_discovery import (
    load_within_filter_discovery,
    publish_within_filter_discovery,
)


def build_handoff(tmp_path, monkeypatch):
    import oddsjam_ev.io.experiment_register as experiments
    import oddsjam_ev.io.paper_definitions as definitions
    import oddsjam_ev.io.suggestion_handoff as handoff

    run, broad, queue, _, pin = publications(tmp_path)
    selected = load_research_queue(queue, run, broad)
    rule = next(
        r
        for r in selected["rows"]
        if r["product"] == "exchange" and r["candidate_id"] in selected["selected"]
    )
    ident = run.result["run_id"]
    outputs = run.result["outputs"]
    discovery = publish_within_filter_discovery(
        *(Path(outputs[n]["path"]) for n in ("canonical", "atlas", "sizing_diagnostics")),
        tmp_path / "within",
        MultidimensionalConfig(views=[["sportsbook"]]),
    )
    priorities = publish_prioritization(
        discovery,
        Path(outputs["sizing_diagnostics"]["path"]),
        tmp_path / "priorities",
        PrioritizationConfig(),
    )
    candidates = load_within_filter_discovery(discovery)["signal_candidates"]
    exact = (
        candidates.loc[candidates.predicate_json.str.contains('"Demo Exchange"')].iloc[0].to_dict()
    )
    cfg = configuration(exact)
    cfg["baselines"][0]["settings"]["sportsbooks"] = value(["Demo Exchange", "Comparison Exchange"])
    publication = publish_decisions(discovery, priorities, cfg, tmp_path / "config", STAMP, STAMP)
    sheet = next(
        r
        for r in load_decisions(publication)["records"]
        if r["candidate_id"] == exact["candidate_id"] and r["design"] == "subgroup_tracking"
    )
    assert sheet["setup_status"] == "ready_for_operator_configuration_review", sheet["blockers"]
    p = complete(exact)["protocol"]
    p["baseline"]["filter_config"] = {
        row["control"]: row["baseline_value"] for row in sheet["settings"]
    }
    p["baseline"]["evidence_reference"] = sheet["baseline"]["evidence_reference"]
    p["configuration_reference"] = {
        "contract_version": 1,
        "publication_id": publication.name,
        "decision_id": sheet["decision_id"],
        "record_sha256": sheet["record_sha256"],
    }
    for module in (definitions, handoff, experiments):
        monkeypatch.setattr(module, "utc_now", lambda: STAMP)
    definition_root = tmp_path / "paper"
    saved = register_definition(
        definition_root,
        discovery,
        priorities,
        exact["candidate_id"],
        "exchange-review",
        p,
        "Owner",
        "Freeze exact paper controls",
        decision_publication=publication,
    )
    frozen = publish_definitions(definition_root, tmp_path / "definitions", STAMP)
    root = tmp_path / "journal"
    study = tmp_path / "study"
    revision = save_suggestion(
        root,
        "demo-exchange",
        run.root,
        ident,
        broad,
        queue,
        rule["candidate_id"],
        "Owner",
        "Review evidence",
        brief_pin=pin,
    )
    return {
        "run": run,
        "broad": broad,
        "queue": queue,
        "root": root,
        "study": study,
        "revision": revision,
        "saved": saved,
        "frozen": frozen,
        "definition_root": definition_root,
        "discovery": discovery,
        "priorities": priorities,
        "configuration": publication,
        "pin": pin,
    }


def test_global_rule_requires_exact_parent_and_ready_definition(tmp_path, monkeypatch):
    c = build_handoff(tmp_path, monkeypatch)
    evidence = c["revision"]["payload"]
    assert evidence["rule"]["filter_id"] is None
    verify_handoff(evidence, c["saved"], c["discovery"], c["configuration"])
    mismatched = copy.deepcopy(evidence)
    mismatched["parent_membership"] = "different"
    with pytest.raises(ValueError, match="matching wagers"):
        verify_handoff(mismatched, c["saved"], c["discovery"], c["configuration"])
    changed = copy.deepcopy(evidence)
    changed["rule"]["branches"].append([["sportsbook", "==", "Other"]])
    with pytest.raises(ValueError, match="AND rule"):
        verify_handoff(changed, c["saved"], c["discovery"], c["configuration"])
    incomplete = copy.deepcopy(c["saved"])
    incomplete["protocol"].pop("configuration_reference")
    with pytest.raises(ValueError, match="configuration-bound"):
        verify_handoff(evidence, incomplete, c["discovery"], c["configuration"])


def reviewed_handoff(tmp_path, monkeypatch):
    c = build_handoff(tmp_path, monkeypatch)
    linked = link_suggestion(
        c["root"],
        "demo-exchange",
        c["revision"]["event_id"],
        "Owner",
        "Verify exact paper setup",
        definitions=c["frozen"],
        definition_register=c["definition_root"],
        version_id=c["saved"]["version_id"],
        discovery=c["discovery"],
        configuration=c["configuration"],
        experiments=c["study"],
    )
    bundle = publish_definition_proposal(
        c["frozen"],
        c["saved"]["version_id"],
        tmp_path / "proposals",
        "TEST - Synthetic",
        "Capture every parent observation",
    )
    proposal = load_recommendations(bundle)["proposals"].iloc[0]
    protocol = json.loads(proposal.prospective_protocol_json)
    p = proposal.proposal_id
    review = record_decision(
        c["root"], bundle, p, "UNDER_REVIEW", "Owner", "Read protocol", "PROPOSED"
    )
    approved = record_decision(
        c["root"],
        bundle,
        p,
        "APPROVED",
        "Owner",
        "Paper setup approved",
        "UNDER_REVIEW",
        review["event_id"],
    )
    assert approved["suggestion_event_id"] == linked["event_id"]

    def register(target):
        return register_experiment(
            target,
            bundle,
            c["root"],
            p,
            approved["event_id"],
            protocol,
            "Owner",
            "Register proposal",
        )

    registered = register(c["study"])
    return {**c, "registration": registered, "register_again": register, "protocol": protocol}


def test_link_approval_and_registration_then_stale_handoff(tmp_path, monkeypatch):
    c = reviewed_handoff(tmp_path, monkeypatch)
    registered = c["registration"]
    linked = next(row for row in read_review_journal(c["root"]) if row.get("action") == "LINK")
    before = (c["study"] / "00000001.json").read_bytes()
    record_suggestion_review(
        c["root"],
        "demo-exchange",
        "MODIFY",
        "Owner",
        "Review a future adjustment",
        linked["event_id"],
    )
    with pytest.raises(ValueError, match="handoff is stale"):
        c["register_again"](tmp_path / "other-experiments")
    from oddsjam_ev.io.experiment_register import record_experiment_event

    with pytest.raises(ValueError, match="handoff is stale"):
        record_experiment_event(
            c["study"],
            registered["experiment_id"],
            "TRANSITION",
            {"to_status": "RUNNING"},
            "Owner",
            "Attempt launch",
            registered["event_id"],
        )
    assert (c["study"] / "00000001.json").read_bytes() == before
    assert (
        replay_experiments(read_experiment_events(c["study"]))[registered["experiment_id"]][
            "status"
        ]
        == "REGISTERED"
    )
    assert [row.get("action", row.get("to_status")) for row in read_review_journal(c["root"])] == [
        "SAVE",
        "LINK",
        "UNDER_REVIEW",
        "APPROVED",
        "MODIFY",
    ]
