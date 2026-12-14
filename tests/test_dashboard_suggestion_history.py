"""Show an earlier launched study while a refreshed suggestion remains unlinked."""

from dataclasses import asdict, replace
from pathlib import Path

import yaml
from streamlit.testing.v1 import AppTest
from test_prospective_integration import launch
from test_research_queue_publication import publications
from test_suggestion_handoff import reviewed_handoff

from oddsjam_ev.analysis.experiments import replay_experiments
from oddsjam_ev.dashboard.artifacts import DashboardConfig
from oddsjam_ev.io.decision_register import read_review_journal
from oddsjam_ev.io.experiment_register import read_experiment_events
from oddsjam_ev.io.research_queue import load_research_queue
from oddsjam_ev.io.research_suggestions import current_suggestion, save_suggestion


def revision_demo(tmp_path, monkeypatch):
    context = reviewed_handoff(tmp_path, monkeypatch)
    compatibility = {
        "root": context["study"],
        "last": context["registration"],
        "protocol": context["protocol"],
    }
    launched = launch(compatibility, monkeypatch)
    earlier = read_experiment_events(context["study"])
    assert earlier[-1] == launched

    refreshed = tmp_path / "refresh"
    refreshed.mkdir()
    run, broad, queue, _, pin = publications(refreshed)
    latest = load_research_queue(queue, run, broad)
    selection = next(
        r
        for r in latest["rows"]
        if r["product"] == "exchange" and r["candidate_id"] in latest["selected"]
    )
    previous = next(r for r in read_review_journal(context["root"]) if r.get("action") == "LINK")
    assert (
        current_suggestion(
            read_review_journal(context["root"]), "demo-exchange", previous["event_id"]
        )[-1]
        == previous
    )
    replacement = save_suggestion(
        context["root"],
        "demo-exchange",
        run.root,
        run.result["run_id"],
        broad,
        queue,
        selection["candidate_id"],
        "Owner",
        "Review the refreshed report",
        expected=previous["event_id"],
        brief_pin=pin,
    )
    assert (
        replacement["payload"]["report"]["run_id"]
        != context["revision"]["payload"]["report"]["run_id"]
    )
    assert read_experiment_events(context["study"]) == earlier
    assert replay_experiments(earlier)[launched["experiment_id"]]["status"] == "RUNNING"
    return context, run, replacement


def test_show_revisions_decisions_and_exact_running_study(tmp_path, monkeypatch):
    context, run, replacement = revision_demo(tmp_path, monkeypatch)
    settings = DashboardConfig(artifact_root=str(run.root), workspace_shell=True)
    path = tmp_path / "dashboard.yaml"
    path.write_text(yaml.safe_dump(asdict(settings)))
    monkeypatch.setenv("ODDSJAM_DASHBOARD_CONFIG", str(path))
    app = AppTest.from_file(
        Path(__file__).parents[1] / "dashboard/app.py", default_timeout=30
    ).run()
    assert not any(b.label == "Suggestion history" for b in app.button)
    path.write_text(
        yaml.safe_dump(
            asdict(
                replace(
                    settings,
                    suggestion_journal_root=str(context["root"]),
                    suggestion_experiment_root=str(context["study"]),
                )
            )
        )
    )
    app.run().button(key="task-Suggestion history").click().run()
    assert not app.error and not app.exception
    assert any("has no paper definition link" in item.value for item in app.caption)
    assert any(
        "Changed fields" in item.value and "Source report" in item.value for item in app.markdown
    )
    select = next(item for item in app.selectbox if item.label == "Revision")
    assert select.value == replacement["suggestion_version_id"]
    select.set_value(context["revision"]["suggestion_version_id"]).run()
    assert not app.error and not app.exception
    assert any("Paper definition" in item.value for item in app.markdown)
    assert any("Running" in table.value.to_string() for table in app.table)
    assert any("updated revision" in item.value for item in app.info)
    corrupt = context["root"] / "00000001.json"
    corrupt.write_text("{}")
    app.run()
    assert any("could not be verified" in item.value for item in app.error)
