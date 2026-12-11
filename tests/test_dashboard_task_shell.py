"""Opt-in task routes preserve the selected verified report and legacy dashboard."""

from dataclasses import asdict
from pathlib import Path

import pytest
import test_dashboard_workspace
import yaml
from streamlit.testing.v1 import AppTest

from oddsjam_ev.dashboard.artifacts import DashboardConfig, load_published_run

APP = Path(__file__).resolve().parents[1] / "dashboard/app.py"
attached = test_dashboard_workspace.attached
workspace_sources = test_dashboard_workspace.workspace_sources


def open_shell(root, tmp_path, monkeypatch, **settings):
    path = tmp_path / "task-shell.yaml"
    path.write_text(
        yaml.safe_dump({"artifact_root": str(root), "workspace_shell": True, **settings})
    )
    monkeypatch.setenv("ODDSJAM_DASHBOARD_CONFIG", str(path))
    return AppTest.from_file(str(APP))


def test_task_routes_keep_the_selected_scope(dashboard_run, tmp_path, monkeypatch):
    root, run_id = dashboard_run
    app = open_shell(root, tmp_path, monkeypatch).run(timeout=30)
    assert not app.exception and not app.error
    assert app.session_state.page == "Start"
    assert app.sidebar.selectbox(key="selected_run").value == run_id
    assert any(expander.label == "Source details" for expander in app.expander)
    assert any("Analysis cutoff" in message.value for message in app.markdown)
    app.sidebar.selectbox(key="mode").select("paper").run(timeout=30)
    for route, expected in (
        ("Opportunities", "No verified review queue"),
        ("Paper-test definitions", "No paper-test definition snapshot"),
        ("Explore history", "Verified visual diagnostics are not linked"),
    ):
        app.button(key=f"task-{route}").click().run(timeout=30)
        assert not app.exception and not app.error, [error.value for error in app.error]
        assert app.session_state.page == route
        assert app.sidebar.selectbox(key="mode").value == "paper"
        assert app.sidebar.selectbox(key="selected_run").value == run_id
        assert any(expected in notice.value for notice in app.info)


def test_shell_flag_requires_boolean():
    assert not DashboardConfig().workspace_shell
    with pytest.raises(ValueError, match="boolean"):
        DashboardConfig(workspace_shell="yes")


def test_candidate_link_reset_and_corrupt_attachment(workspace_sources, tmp_path, monkeypatch):
    run, cfg, queues, _ = workspace_sources
    published = test_dashboard_workspace.get_workspace(run, cfg)
    records = published["queues"]["records"]
    record = next(r for r in records if r["queue"] == "investigations")
    candidate = record["candidate_id"]
    settings = {**asdict(cfg), "workspace_shell": True, "min_analyzed_wagers": 1}
    app = open_shell(cfg.artifact_root, tmp_path, monkeypatch, **settings)
    app.query_params["candidate"] = candidate
    app.run(timeout=30)
    assert not app.exception and not app.error, [error.value for error in app.error]
    assert app.session_state.page == "Overview"
    assert app.selectbox(key="decision_selected").value == candidate
    assert app.table

    app.sidebar.selectbox(key="mode").set_value(record["execution_status"]).run(timeout=30)
    app.sidebar.selectbox(key="filter_product").set_value(record["product"]).run(timeout=30)
    app.sidebar.selectbox(key="filter_signal_saved").set_value(record["filter_id"]).run(timeout=30)
    assert app.selectbox(key="decision_selected").value == candidate
    next(button for button in app.button if button.label == "Reset selection").click().run(
        timeout=30
    )
    assert "candidate" not in app.query_params
    assert app.sidebar.selectbox(key="mode").value == record["execution_status"]
    assert app.sidebar.selectbox(key="filter_product").value == record["product"]
    assert app.sidebar.selectbox(key="selected_run").value == run.result["run_id"]
    assert app.sidebar.selectbox(key="filter_signal_saved").value == "all"

    app.selectbox(key="decision_selected").set_value(candidate).run(timeout=30)
    app.sidebar.selectbox(key="selected_run").set_value(None).run(timeout=30)
    assert "candidate" not in app.query_params
    app.sidebar.selectbox(key="selected_run").set_value(run.result["run_id"]).run(timeout=30)
    assert app.session_state.page == "Start"
    app.button(key="task-Opportunities").click().run(timeout=30)
    next(
        button for button in app.button if button.label == "Browse all ideas in scope"
    ).click().run(timeout=30)
    assert app.session_state.page == "Overview"
    app.selectbox(key="decision_selected").set_value(candidate).run(timeout=30)
    assert app.selectbox(key="decision_selected").value == candidate

    (queues / "review.json").write_text("unverified data")
    app.button(key="task-Opportunities").click().run(timeout=30)
    assert not app.exception
    assert any("Decision workspace could not be verified" in msg.value for msg in app.error)
    assert any("No verified review queue" in msg.value for msg in app.info)
    assert not app.table


def test_shared_report_is_reverified_across_connections(dashboard_run, tmp_path, monkeypatch):
    root, run_id = dashboard_run
    first = open_shell(root, tmp_path, monkeypatch).run(timeout=30)
    second = open_shell(root, tmp_path, monkeypatch).run(timeout=30)
    assert first.session_state.published_run is second.session_state.published_run
    assert "bet_legs" not in first.session_state.published_run.tables["canonical"]
    first.sidebar.selectbox(key="mode").select("paper").run(timeout=30)
    assert second.sidebar.selectbox(key="mode").value == "all"

    report = load_published_run(root, run_id)
    next(path for path in report.expected_files if path.name == "bet_legs.parquet").write_bytes(
        b"changed"
    )
    third = open_shell(root, tmp_path, monkeypatch).run(timeout=30)
    assert "published_run" not in third.session_state
    assert any("no longer verifiable" in error.value for error in third.error)
