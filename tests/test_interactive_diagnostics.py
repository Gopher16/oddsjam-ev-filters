"""R14 coverage from persisted membership to interactive presentation."""

from dataclasses import asdict, replace

import pytest
import yaml
from streamlit.testing.v1 import AppTest
from test_dashboard_chart_contracts import matched_workspace  # noqa: F401
from test_dashboard_workspace import APP, attached, workspace_sources  # noqa: F401

from oddsjam_ev.dashboard import decision_charts as charts
from oddsjam_ev.dashboard.artifacts import DashboardConfig
from oddsjam_ev.dashboard.diagnostic_selection import cohort_candidates, cohort_keys


def test_cohort_identity_and_handoff(matched_workspace):  # noqa: F811
    tables = matched_workspace["visuals"]
    rows = tables["visual_cohorts"]
    rows = rows.query(
        "view == 'liquidity_bucket' and eligible_count == 3 and execution_status == 'real_money'"
    )
    row = rows.query("scope_kind == 'population'").iloc[0]
    candidates = cohort_candidates(tables, row)
    assert candidates.bet_id.tolist() == ["a", "b", "e"]
    assert candidates.ev_matched.tolist() == [True, True, False]
    assert candidates.joint_matched.tolist() == [True, False, False]

    other_scope = tables["visual_cohorts"].query("scope_kind == 'filter'").scope_id.iloc[0]
    for bad in (
        {**row, "cohort_fingerprint": "other"},
        {**row, "scope_id": other_scope},
        {**row, "ev_matched_count": 0},
    ):
        assert cohort_candidates(tables, bad) is None
    overall = tables["visual_cohorts"].query("view == 'overall'")
    assert len(set(cohort_keys(overall))) == len(overall)


def test_linked_band_measures_missing_zero_and_no_fake_closing(matched_workspace):  # noqa: F811
    frame = (
        matched_workspace["visuals"]["visual_cohorts"]
        .query(
            "view == 'ev_bucket' and scope_kind == 'population' and execution_status == 'real_money'"
        )
        .assign(cohort_key=lambda rows: cohort_keys(rows))
    )
    spec = charts.bucket_panel(frame, linked=True).to_dict()
    top, volume, profits = spec["vconcat"]
    pick = next(p for p in spec["params"] if p["name"] == "cohort_pick")
    assert pick["select"]["fields"] == ["cohort_key"]
    assert len(pick["views"]) == 3
    values = top["data"]["values"]
    assert {r["basis"] for r in values} == {"Joint EV and closing", "Advertised EV matched"}
    assert all(
        r["basis"] == "Joint EV and closing"
        for r in values
        if r["series"] == "Fair closing-reference EV estimate"
    )
    assert all(row["label"] != "Advertised EV unavailable" for row in values)
    totals = (
        spec["datasets"][volume["data"]["name"]] if "datasets" in spec else volume["data"]["values"]
    )
    unavailable = next(r for r in totals if r["label"] == "Advertised EV unavailable")
    assert unavailable["reported_profit_usd"] == 0
    assert unavailable["eligible_count"] == 1
    assert profits["encoding"]["y"]["field"] == "reported_profit_usd"


@pytest.mark.parametrize("equal", [False, True])
def test_linked_scatter_and_heatmap_keep_the_published_coordinates(matched_workspace, equal):  # noqa: F811
    rows = matched_workspace["visuals"]["visual_cohorts"]
    rows = rows.query("scope_kind == 'population' and execution_status == 'real_money'").assign(
        cohort_key=lambda frame: cohort_keys(frame)
    )
    scatter_rows = rows.query("view == 'platform'").copy()
    metric = "ev_matched_equal_stake_return" if equal else "ev_matched_roi"
    scatter_rows[metric] = 12.0  # Extreme published coordinate, with no viewport cap.
    scatter = charts.ev_scatter(scatter_rows, equal=equal, linked=True).to_dict()
    identity, _, points = scatter["layer"]
    assert points["data"]["values"][0][metric] == 12.0
    assert points["data"]["values"][0]["return_minus_ev"] > 11.9
    assert identity["data"]["values"][-1]["y"] == 12.0
    heat_rows = rows.query(
        "view == 'liquidity_ev' and ev_matched_count > 0 and "
        "not category_json.str.contains('<unavailable>')"
    )
    heat = charts.liquidity_heatmap(heat_rows, equal=equal, linked=True).to_dict()
    assert heat["vconcat"][0]["encoding"]["color"]["field"] == metric
    assert heat["vconcat"][1]["encoding"]["x"]["field"] == metric
    assert heat["vconcat"][1]["transform"][0]["filter"]["param"] == "cohort_pick"


def test_dashboard_flag_selection_reset_and_source_gate(workspace_sources, tmp_path, monkeypatch):  # noqa: F811
    _, cfg, _, _ = workspace_sources
    config = tmp_path / "enhanced.yaml"
    config.write_text(yaml.safe_dump(asdict(replace(cfg, interactive_diagnostics=True))))
    monkeypatch.setenv("ODDSJAM_DASHBOARD_CONFIG", str(config))
    app = AppTest.from_file(str(APP)).run(timeout=30)
    app.sidebar.selectbox(key="page").set_value("Explore history").run(timeout=30)
    app.sidebar.number_input(key="filter_min_wagers").set_value(1).run(timeout=30)
    assert not app.exception and not app.error
    report = app.sidebar.selectbox(key="selected_run").value
    funding = app.sidebar.selectbox(key="mode").value
    selector = app.selectbox(key="diagnostic_cohort_selection")
    selector.select_index(0).run(timeout=30)
    assert any("Recorded candidates" in message.value for message in app.markdown)
    next(button for button in app.button if button.label == "Clear chart selection").click().run(
        timeout=30
    )
    assert app.selectbox(key="diagnostic_cohort_selection").value is None
    assert app.sidebar.selectbox(key="selected_run").value == report
    assert app.sidebar.selectbox(key="mode").value == funding

    app.selectbox(key="diagnostic_chart").select("Liquidity × EV").run(timeout=30)
    assert any("Chart blocked" in item.value for item in app.info)
    app.selectbox(key="diagnostic_chart").select("Profit by group").run(timeout=30)
    assert app.selectbox(key="diagnostic_cohort_selection").value is None
    config.write_text(yaml.safe_dump(asdict(cfg)))
    app.run(timeout=30)
    assert not any(item.label == "Inspect a published cohort" for item in app.selectbox)
    assert not app.exception and not app.error
    with pytest.raises(ValueError, match="enabled explicitly"):
        DashboardConfig(interactive_diagnostics="yes")
