"""Published calendar rows retain their exact dates, counts and candidate scope."""

from dataclasses import asdict, replace

import pandas as pd
import pytest
import yaml
from streamlit.testing.v1 import AppTest
from test_dashboard_chart_contracts import matched_workspace  # noqa: F401
from test_dashboard_workspace import APP, attached, workspace_sources  # noqa: F401

from oddsjam_ev.analysis.visual_features import _date
from oddsjam_ev.dashboard import calendar_charts as charts
from oddsjam_ev.dashboard.artifacts import DashboardConfig
from oddsjam_ev.dashboard.calendar_queries import calendar_keys, calendar_members


def test_period_window_membership_and_gap(matched_workspace):  # noqa: F811
    visuals = matched_workspace["visuals"]
    periods = visuals["visual_periods"]
    population = (
        periods.loc[
            periods.scope_kind.eq("population")
            & periods.execution_status.eq("real_money")
            & periods.platform.isna()
            & periods.resolution.eq("D")
        ]
        .assign(date=lambda part: part.period_start.str[:10])
        .set_index("date")
    )
    zero = population.loc["2026-01-12"]
    assert zero.reported_profit_usd == 0 and zero.boundary_period
    assert calendar_members(visuals, zero, activity=False).bet_id.tolist() == ["e"]
    gap = population.loc["2026-01-06"]
    assert pd.isna(gap.reported_profit_usd)
    assert calendar_members(visuals, gap, activity=False) is None

    filter_period = periods.loc[
        periods.filter_id.eq("first") & periods.platform.eq("A") & periods.resolution.eq("M")
    ].iloc[0]
    assert filter_period.period_end_exclusive.startswith("2026-02-01")
    member = calendar_members(visuals, filter_period, activity=False)
    assert member.bet_id.tolist() == ["a", "b"]
    assert member.source_date.tolist() == ["2026-01-05", "2026-01-07"]
    assert (
        calendar_members(visuals, {**filter_period, "candidate_count": 5}, activity=False) is None
    )
    assert len(set(calendar_keys(periods, activity=False))) == len(periods)


def test_activity_bucket_keeps_literal_clock_and_denominator(matched_workspace):  # noqa: F811
    visuals = matched_workspace["visuals"]
    rows = visuals["visual_activity"].query(
        "view == 'hour' and scope_kind == 'population' and execution_status == 'real_money'"
    )
    row = rows.loc[rows.category_json.str.contains("23")].iloc[0]
    source = calendar_members(visuals, row, activity=True)
    assert source.bet_id.tolist() == ["a", "e"]
    assert source.source_date.nunique() == row.active_source_day_denominator == 2
    assert (
        calendar_members(visuals, {**row, "active_source_day_denominator": 3}, activity=True)
        is None
    )
    assert "23:00" in charts.activity_frame(rows).activity_label.tolist()


@pytest.mark.parametrize(
    "source",
    ["2026-11-01T01:30:00-05:00", "2026-11-01T01:30:00-06:00", "2026-11-01T01:30:00"],
)
def test_dst_fold_and_unknown_zone_keep_the_literal_clock(source):
    assert _date(source)[:2] == ("2026-11-01", 1)


def test_calendar_spec_preserves_legend_selection_and_unknown_gaps(matched_workspace):  # noqa: F811
    rows = matched_workspace["visuals"]["visual_periods"]
    rows = rows.loc[rows.resolution.eq("D") & rows.scope_kind.eq("population")].copy()
    rows["calendar_key"] = calendar_keys(rows, activity=False)
    rows["series"] = rows.execution_status + " · " + rows.platform.fillna("Overall")
    metric = "cumulative_attributed_reported_profit_usd"
    chart = charts.period_chart(charts.period_frame(rows), metric).to_dict()
    params = {param["name"]: param for param in chart["params"]}
    assert params["calendar_series"]["bind"] == "legend"
    assert params["calendar_pick"]["select"]["fields"] == ["calendar_key"]
    assert chart["layer"][0]["mark"]["invalid"] == "break-paths-show-domains"
    assert chart["layer"][0]["encoding"]["x"]["scale"]["type"] == "utc"
    values = chart["data"]["values"]
    assert any(row[metric] is None and row["observation"] == "Unobserved" for row in values)
    assert any(
        row["reported_profit_usd"] == 0 and row["observation"] == "Observed" for row in values
    )


def test_dashboard_calendar_flag_and_activity_ignores_performance_threshold(
    workspace_sources,  # noqa: F811
    tmp_path,
    monkeypatch,
):
    _, cfg, _, _ = workspace_sources
    config = tmp_path / "calendar.yaml"
    config.write_text(yaml.safe_dump(asdict(replace(cfg, calendar_exploration=True))))
    monkeypatch.setenv("ODDSJAM_DASHBOARD_CONFIG", str(config))
    app = AppTest.from_file(str(APP)).run(timeout=30)
    app.sidebar.selectbox(key="page").set_value("Explore history").run(timeout=30)
    app.sidebar.number_input(key="filter_min_wagers").set_value(1000000).run(timeout=30)
    diagnostic = app.selectbox(key="diagnostic_chart")
    assert "Stake concentration over time" in diagnostic.options
    assert app.sidebar.selectbox(key="filter_signal_saved").label == "Saved filter"
    diagnostic.select("Cumulative profit by platform").run(timeout=30)
    assert app.checkbox(key="diagnostic_platforms").value is False
    app.radio(key="diagnostic_resolution").set_value("D").run(timeout=30)
    periods = app.selectbox(key="diagnostic_calendar_selection").options
    assert periods and all("(exclusive)" not in period for period in periods)
    for name in (
        "Cumulative profit by platform",
        "Stake concentration over time",
        "Bet volume over time",
        "Average weekday / hour activity",
    ):
        app.selectbox(key="diagnostic_chart").select(name).run(timeout=30)
        assert not app.exception and not app.error, name
        assert app.selectbox(key="diagnostic_calendar_selection").options
    app.selectbox(key="diagnostic_calendar_selection").select_index(0).run(timeout=30)
    assert any(item.label == "Calendar investigation" for item in app.expander)
    next(button for button in app.button if button.label == "Clear calendar selection").click().run(
        timeout=30
    )
    assert app.selectbox(key="diagnostic_calendar_selection").value is None

    config.write_text(yaml.safe_dump(asdict(cfg)))
    app.run(timeout=30)
    assert not any("Inspect a published" in item.label for item in app.selectbox)
    assert "Stake concentration over time" not in app.selectbox(key="diagnostic_chart").options
    with pytest.raises(ValueError, match="explicitly"):
        DashboardConfig(calendar_exploration="yes")
