"""Opt-in task routes preserve the selected verified report and legacy dashboard."""

from pathlib import Path

import pytest
import yaml
from streamlit.testing.v1 import AppTest

from oddsjam_ev.dashboard.artifacts import DashboardConfig

APP = Path(__file__).resolve().parents[1] / "dashboard/app.py"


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
