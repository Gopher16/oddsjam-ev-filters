"""Exercise opt-in research brief review and versioning through the dashboard."""

from dataclasses import asdict, replace

import yaml
from streamlit.testing.v1 import AppTest
from test_dashboard_workspace import APP, attached, workspace_sources  # noqa: F401

from oddsjam_ev.io.research_briefs import brief_catalogue, load_brief


def test_review_and_save_brief_without_mutating_publication(
    workspace_sources,  # noqa: F811
    tmp_path,
    monkeypatch,
):
    run, cfg, _, _ = workspace_sources
    root = tmp_path / "private-briefs"
    config = tmp_path / "dashboard.yaml"
    config.write_text(yaml.safe_dump(asdict(replace(cfg, workspace_shell=True))))
    monkeypatch.setenv("ODDSJAM_DASHBOARD_CONFIG", str(config))
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not any(button.label == "Refine my research" for button in app.button)
    config.write_text(
        yaml.safe_dump(asdict(replace(cfg, workspace_shell=True, research_briefs_root=str(root))))
    )
    app.run()
    app.button(key="task-Opportunities").click().run()
    baseline_shortlist = [item.value for item in app.markdown]
    app.button(key="task-Refine my research").click().run()
    assert not app.error and not app.exception
    assert any("Separate multiple names with commas" in item.value for item in app.caption)
    assert not any("fictional venue names" in item.value for item in app.caption)
    config.write_text(
        yaml.safe_dump(
            asdict(
                replace(
                    cfg,
                    workspace_shell=True,
                    research_briefs_root=str(root),
                    research_briefs_demo=True,
                )
            )
        )
    )
    app.run()
    assert any("Book and Other are fictional venue names" in item.value for item in app.caption)

    def field(label, widgets):
        return next(item for item in widgets if item.label == label)

    field("Brief name", app.text_input).set_value("Synthetic research brief")
    field("Research notes", app.text_area).set_value("What if advertised EV is above 2.5%?")
    field("Review brief", app.button).click().run()
    assert not root.exists()
    assert any("Open research question" in item.value for item in app.text)
    field("Save reviewed brief", app.button).click().run()
    heads = brief_catalogue(root)
    assert len(heads) == 1
    first = heads[0]
    assert first["source"]["run_id"] == run.result["run_id"]
    assert first["intent"]["ranges"]["ev"]["strength"] == "unrestricted"
    assert first["intent"]["sports"]["include"] == []

    field("Research breadth", app.selectbox).set_value("specialized")
    field("Review brief", app.button).click().run()
    assert brief_catalogue(root) == heads
    field("Save reviewed brief", app.button).click().run()
    first, second = load_brief(root, first["brief_id"])
    assert second["previous_version_id"] == first["version_id"]
    assert second["intent"]["breadth"] == "specialized"

    app.button(key="task-Opportunities").click().run()
    assert [item.value for item in app.markdown] == baseline_shortlist
    run.verify()
