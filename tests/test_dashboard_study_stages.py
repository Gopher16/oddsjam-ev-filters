"""Exercise Active studies with verified synthetic publications on the normal route."""

import json
from dataclasses import asdict, replace
from datetime import date
from pathlib import Path
from shutil import copytree

import pytest
import yaml
from streamlit.testing.v1 import AppTest
from test_filter_lifecycle import event, settings
from test_prospective_integration import command, enroll, launch, settle
from test_suggestion_handoff import reviewed_handoff

from oddsjam_ev.dashboard.artifacts import DashboardConfig
from oddsjam_ev.dashboard.pages.study_stages import paper_stage
from oddsjam_ev.io.experiment_reports import load_experiment_report, publish_experiment_report
from oddsjam_ev.io.filter_lifecycle import publish_lifecycle_report
from oddsjam_ev.io.source_csv import fingerprint

ROOT = Path(__file__).resolve().parents[1]


def study_demo(root, monkeypatch, *, review=False):
    """Build the owner preview from append-only test writers and matching artifacts."""
    c = reviewed_handoff(root, monkeypatch)
    run = c["run"]
    study = {"root": c["study"], "last": c["registration"], "protocol": c["protocol"]}
    launch(study, monkeypatch)
    for key, decision, kelly, capacity in (
        ("passed", "pass", None, None),
        ("paper", "paper_execute", 12, 4),
        ("unreviewed", None, None, None),
    ):
        enroll(study, monkeypatch, key)
        if decision:
            command(
                study,
                monkeypatch,
                "RECORD_PAPER_DECISION",
                {
                    "definition_version_id": c["saved"]["version_id"],
                    "enrollment_id": key,
                    "decision": decision,
                    "kelly_stake_usd": kelly,
                    "checked_capacity_usd": capacity,
                    "evidence_reference": "Fictional decision-time review",
                },
                "2030-01-02T00:03:00Z",
            )
    canonical = Path(run.result["outputs"]["canonical"]["path"])
    reports = root / "experiment-reports"
    cutoff = "2030-01-02T00:03:00Z"
    if review:
        cutoff = _reviewed_paper_demo(study, monkeypatch, canonical, reports)
    prospective = publish_experiment_report(c["study"], canonical, reports, cutoff)
    assert publish_experiment_report(c["study"], canonical, reports, cutoff) == prospective
    c["journal"] = root / "filter-journal"
    policy = json.loads((ROOT / "configs/filter_review_policy.example.json").read_text())
    application_stamp = "2030-01-02T00:03:00Z"
    declared = event(c, monkeypatch, "POLICY", policy, application_stamp)
    application = event(
        c,
        monkeypatch,
        "BASELINE",
        {
            "filter_id": "Demo verified PROD",
            "policy_event_id": declared["event_id"],
            "status": "PROD",
            "effective_at_utc": "2030-01-02T00:00:00Z",
            "settings": settings("Demo Book"),
            "legacy_context": "Fictional historically applied filter",
            "evidence_reference": "Synthetic owner confirmation",
        },
        application_stamp,
    )
    if review:
        _funded_demo(c, monkeypatch, application)
        event(
            c,
            monkeypatch,
            "DECISION",
            {
                "action": "inconclusive",
                "policy_event_id": declared["event_id"],
                "experiment_register": str(c["study"]),
                "experiment_id": study["last"]["experiment_id"],
                "review_report": str(prospective),
                "review_event_id": study["last"]["event_id"],
                "evidence_reference": "Pending outcomes and shallow event support",
            },
            cutoff,
        )
    lifecycle = publish_lifecycle_report(c["journal"], root / "lifecycle-reports", cutoff)
    cfg = DashboardConfig(
        artifact_root=str(run.root),
        workspace_shell=True,
        study_stages=True,
        study_review=review,
        evidence_root=str(root),
        suggestion_journal_root=str(c["root"]),
        paper_definitions_publication=str(c["frozen"].relative_to(root)),
        prospective_report_publication=str(prospective.relative_to(root)),
        lifecycle_report_publication=str(lifecycle.relative_to(root)),
        evidence_publications={
            run.result["run_id"]: {
                "discovery": str(c["discovery"].relative_to(root)),
                "prioritization": str(c["priorities"].relative_to(root)),
            },
        },
    )
    return cfg, prospective


def _reviewed_paper_demo(study, monkeypatch, canonical, reports):
    earlier = settle(study, monkeypatch, "paper", "lost")
    command(
        study,
        monkeypatch,
        "SETTLE",
        {
            "enrollment_id": "paper",
            "result": "won",
            "outcome_available_at_utc": "2030-01-02T20:00:00Z",
            "evidence_reference": "Corrected result evidence",
            "supersedes_event_id": earlier["event_id"],
            "correction_reason": "Synthetic result amendment",
        },
        "2030-01-03T08:00:00Z",
    )
    due = "2030-02-04T00:00:00Z"
    cutoff = "2030-02-04T00:01:00Z"
    command(
        study,
        monkeypatch,
        "TRANSITION",
        {
            "to_status": "AWAITING_OUTCOMES",
            "ended_at_utc": "2030-02-02T00:00:00Z",
            "evidence_reference": "Scheduled enrollment end confirmed",
        },
        due,
    )
    report = publish_experiment_report(study["root"], canonical, reports, due)
    command(
        study,
        monkeypatch,
        "REVIEW",
        {
            "scheduled_review_utc": due,
            "review_assessment_reference": str(report),
            "evidence_reference": "Fictional scheduled review evidence",
            "notes": "Outcomes and event support remain incomplete.",
        },
        cutoff,
    )
    return cutoff


def _funded_demo(context, monkeypatch, application):
    obs = event(
        context,
        monkeypatch,
        "OBSERVE",
        {
            "application_id": application["event_id"],
            "configuration_sha256": fingerprint(application["payload"]["settings"]),
            "observation_key": "synthetic-funded",
            "event_namespace": "synthetic",
            "event_id": "funded-one",
            "evidence_reference": "Synthetic operator observation",
            "observed_at_utc": "2030-01-02T01:00:00Z",
            "event_start_utc": "2030-01-02T19:00:00Z",
            "execution_mode": "operator_reported_real_money",
            "american_odds": 120,
            "stake_usd": 20,
            "availability_status": "not_checked",
            "selection": "Away",
            "line": "not_applicable",
            "fill_reference": "Fictional accepted wager evidence",
        },
        "2030-01-02T01:01:00Z",
    )
    event(
        context,
        monkeypatch,
        "SETTLE",
        {
            "observation_event_id": obs["event_id"],
            "result": "won",
            "outcome_available_at_utc": "2030-01-02T21:00:00Z",
            "evidence_reference": "Fictional result",
            "reported_net_profit_usd": 15,
            "net_profit_evidence_reference": "Synthetic reported net amount",
        },
        "2030-01-03T00:30:00Z",
    )


@pytest.mark.parametrize(
    ("study", "setup", "overdue", "approved", "label"),
    (
        (None, False, False, False, "Draft"),
        (None, True, True, False, "Ready for review"),
        (None, True, False, True, "Approved · awaiting launch"),
        ("REGISTERED", True, True, True, "Approved · awaiting launch"),
        ("RUNNING", True, False, True, "Active"),
        ("RUNNING", True, True, True, "Review due"),
        ("PAUSED", True, True, True, "Paused"),
        ("AWAITING_OUTCOMES", True, False, True, "Awaiting outcomes"),
        ("READY_FOR_REVIEW", True, False, True, "Review due"),
        ("CLOSED", True, True, True, "Closed"),
    ),
)
def test_stage_requires_evidence(study, setup, overdue, approved, label):
    protocol = {"configuration_reference": {"publication_id": "fixture"}} if setup else {}
    assert (
        paper_stage({"protocol": protocol}, {"status": study} if study else None, overdue, approved)
        == label
    )


def test_dashboard_stage_cards_pin_decisions_and_confirmed_prod(tmp_path, monkeypatch):
    cfg, report = study_demo(tmp_path, monkeypatch)
    tables = load_experiment_report(report)
    decisions = tables["prospective_operator_decisions"].set_index("enrollment_id")
    assert decisions.loc["paper", "kelly_stake_usd"] == 12
    assert decisions.loc["paper", "checked_capacity_usd"] == 4
    observations = tables["prospective_observations"]
    assert observations.result.eq("pending").all()
    assert observations.paper_stake_usd.eq(1).all()

    legacy = tmp_path / "legacy-prospective-report"
    copytree(report, legacy)
    manifest_path = legacy / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    del manifest["specification"]["operator_decision_table_version"]
    del manifest["output_sha256"]["prospective_operator_decisions.parquet"]
    del manifest["table_rows"]["prospective_operator_decisions"]
    manifest["report_id"] = fingerprint(manifest["specification"])
    manifest_path.write_text(json.dumps(manifest))
    (legacy / "prospective_operator_decisions.parquet").unlink()
    assert "prospective_operator_decisions" not in load_experiment_report(legacy)

    path = tmp_path / "dashboard.yaml"
    path.write_text(yaml.safe_dump(asdict(cfg)))
    monkeypatch.setenv("ODDSJAM_DASHBOARD_CONFIG", str(path))
    app = AppTest.from_file(ROOT / "dashboard/app.py", default_timeout=30).run()
    app.button(key="task-Paper-test definitions").click().run()
    assert not app.exception and not app.error
    assert any("Active** · Paper TEST" in e.value for e in app.markdown)
    assert any("2 of 3 enrolled observations" in e.value for e in app.markdown)
    assert any(
        "Total opportunities and unrecorded passes are unknown" in e.value for e in app.caption
    )
    assert any("Operator-confirmed application" in e.value for e in app.markdown)
    assert any(
        "Returns are unavailable with the current settlement evidence." == e.value for e in app.info
    )
    assert not (app.get("arrow_vega_lite_chart") or app.get("vega_lite_chart"))
    assert any(
        "No lifecycle review decision is linked to this definition version." == e.value
        for e in app.info
    )
    assert any("$12.00" in table.value.to_string() for table in app.table)
    assert any("$4.00" in table.value.to_string() for table in app.table)
    assert any("Unknown" in table.value.to_string() for table in app.table)

    path.write_text(yaml.safe_dump(asdict(replace(cfg, prospective_report_publication=None))))
    app.run()
    assert not app.exception and not app.error
    assert any("Approved · awaiting launch" in e.value for e in app.markdown)
    assert not any("2 of 3 enrolled observations" in e.value for e in app.markdown)


def test_review_workspace_preserves_versions_evidence_and_journals(tmp_path, monkeypatch):
    cfg, report = study_demo(tmp_path, monkeypatch, review=True)
    path = tmp_path / "dashboard.yaml"
    path.write_text(yaml.safe_dump(asdict(cfg)))
    monkeypatch.setenv("ODDSJAM_DASHBOARD_CONFIG", str(path))
    pinned = {path: path.read_bytes() for path in tmp_path.rglob("0000*.json")}
    app = AppTest.from_file(ROOT / "dashboard/app.py", default_timeout=30).run()
    app.button(key="task-Paper-test definitions").click().run()
    next(e for e in app.radio if e.label == "Study workspace").set_value("Trends and reviews").run()
    assert not app.exception and not app.error
    assert len(app.get("arrow_vega_lite_chart") or app.get("vega_lite_chart")) == 5
    assert any("Inconclusive" in table.value.to_string() for table in app.table)
    assert any("Outcomes and event support" in table.value.to_string() for table in app.table)
    assert any("No fixed terminal assessment" in e.value for e in app.info)
    assert any("$1.20" in table.value.to_string() for table in app.table)
    app.date_input[0].set_value((date(2030, 1, 2), date(2030, 1, 2))).run()
    assert any("No eligible settled returns" in e.value for e in app.info)
    assert any("Inconclusive" in table.value.to_string() for table in app.table)

    assert all(
        not frame.promotion_eligible.any()
        for name, frame in load_experiment_report(report).items()
        if name in {"prospective_metrics", "prospective_reviews"}
    )
    next(e for e in app.radio if e.label == "Study population").set_value("complement").run()
    assert any("No observations are recorded" in e.value for e in app.info)
    next(e for e in app.radio if e.label == "Evidence source").set_value(
        "Confirmed configuration"
    ).run()
    assert any("No observations are recorded" in e.value for e in app.info)
    next(e for e in app.radio if e.label == "Monitoring population").set_value(
        "operator_reported_real_money"
    ).run()
    assert not app.exception and not app.error
    assert any("$15.00" in table.value.to_string() for table in app.table)
    app.run()
    assert {path: path.read_bytes() for path in pinned} == pinned
