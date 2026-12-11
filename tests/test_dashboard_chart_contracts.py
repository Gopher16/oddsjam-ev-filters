"""Source-to-chart tie-outs for the R13 visual contract catalogue."""

import pandas as pd
import pytest
import test_dashboard_workspace
from test_visual_diagnostics import inputs

from oddsjam_ev.analysis.visual_config import VisualConfig
from oddsjam_ev.analysis.visual_diagnostics import build_visual_diagnostics
from oddsjam_ev.dashboard import decision_charts as charts
from oddsjam_ev.dashboard.decision_queries import chart_rows

attached = test_dashboard_workspace.attached
workspace_sources = test_dashboard_workspace.workspace_sources


def _tie_out_inputs():
    canonical, dimensions, diagnostics = inputs()

    def extend(frame):
        frame.loc[1, ["percentage", "liquidity"]] = ["4", 600]
        excluded_from_ev = frame.iloc[[0]].assign(
            bet_id="e",
            game_id="4",
            created_at="2026-01-12T23:00:00-06:00",
            percentage="",
            clv_source="untrusted",
            reported_stake_usd=20.0,
            reported_profit_usd=0.0,
        )
        if "unit_return" in excluded_from_ev:
            excluded_from_ev = excluded_from_ev.assign(stake=20.0, profit=0.0, unit_return=0.0)
        return pd.concat([frame, excluded_from_ev], ignore_index=True)

    canonical["bet_facts"] = extend(canonical["bet_facts"])
    return canonical, extend(dimensions), extend(diagnostics)


@pytest.fixture
def matched_workspace():
    cfg = VisualConfig(
        liquidity_usd_verified=True,
        liquidity_evidence="Synthetic USD quote readings",
        closing_fair_american_verified=True,
        closing_sources=("fair",),
        closing_evidence="Synthetic fair closing reference",
    )
    tables, _ = build_visual_diagnostics(*_tie_out_inputs(), cfg)
    return {"visuals": tables}


def _series(chart):
    top, bottom = chart.to_dict()["vconcat"]
    return {row["series"]: row for row in top["data"]["values"]}, bottom["data"]["values"]


@pytest.mark.parametrize(
    ("equal", "return_label", "matched_ev", "matched_return"),
    [(False, "Stake-weighted ROI", 0.039, -0.35), (True, "Equal-stake return", 0.035, 0.25)],
)
def test_quote_band_economics_and_chart_cohort_switch(
    matched_workspace, equal, return_label, matched_ev, matched_return
):
    band = chart_rows(
        matched_workspace, "visual_cohorts", mode="real_money", product="exchange"
    ).query("view == 'liquidity_bucket' and eligible_count == 3")
    row = band.iloc[0]
    assert row.category_json == '{"liquidity_bucket": "[500, 1000)"}'
    assert row.eligible_count == 3
    assert row.eligible_stake_usd == 120
    assert row.reported_profit_usd == -35
    assert row.ev_matched_count == 2
    assert row.ev_matched_stake_usd == 100
    assert row.joint_matched_count == 1

    series, volume = _series(charts.bucket_panel(band, equal=equal))
    assert {x["matched_wagers"] for x in series.values()} == {1}
    assert series["Advertised EV"]["value"] == pytest.approx(0.03)
    assert series[return_label]["value"] == 1
    assert series["Fair closing-reference EV estimate"]["value"] == pytest.approx(1 / 3)
    assert volume[0]["eligible_count"] == 3
    assert volume[0]["reported_profit_usd"] == -35

    without_closing, _ = build_visual_diagnostics(
        *_tie_out_inputs(),
        VisualConfig(liquidity_usd_verified=True, liquidity_evidence="Synthetic USD quotes"),
    )
    quote_band = chart_rows(
        {"visuals": without_closing}, "visual_cohorts", mode="real_money"
    ).query("view == 'liquidity_bucket' and eligible_count == 3")
    series, ev_volume = _series(charts.bucket_panel(quote_band, equal=equal))
    assert set(series) == {"Advertised EV", return_label}
    assert {x["matched_wagers"] for x in series.values()} == {2}
    assert series["Advertised EV"]["value"] == pytest.approx(matched_ev)
    assert series[return_label]["value"] == pytest.approx(matched_return)
    assert ev_volume == volume


def test_calendar_and_activity_chart_keep_gaps_and_active_dates(matched_workspace):
    rows = chart_rows(matched_workspace, "visual_periods", mode="real_money").query(
        "resolution == 'D' and platform.isna()"
    )
    chart = charts.calendar(rows, "cumulative_attributed_reported_profit_usd").to_dict()
    points = {row["period_start"][:10]: row for row in chart["data"]["values"]}
    assert chart["mark"]["invalid"] == "break-paths-show-domains"
    assert points["2026-01-05"]["cumulative_attributed_reported_profit_usd"] == 10
    assert points["2026-01-06"]["cumulative_attributed_reported_profit_usd"] is None
    assert points["2026-01-06"]["period_status"] == "unobserved_coverage_unknown"
    assert points["2026-01-12"]["cumulative_attributed_reported_profit_usd"] == -35
    end = rows.loc[rows.period_start.str.startswith("2026-01-12")].iloc[0]
    assert end.period_end_exclusive.startswith("2026-01-13")
    assert end.reported_profit_usd == 0 and end.boundary_period

    activity = chart_rows(matched_workspace, "visual_activity", mode="real_money")
    chart = charts.activity(activity, "hour").to_dict()
    points = {row["source_hour"]: row for row in chart["data"]["values"]}
    assert points[23]["logged_candidate_count"] == 2
    assert points[23]["active_source_day_denominator"] == 2
    assert points[23]["mean_candidates_per_active_source_day"] == 1


def test_verified_publication_totals_and_exact_selection(workspace_sources, matched_workspace):
    run, cfg, _, _ = workspace_sources
    workspace = test_dashboard_workspace.get_workspace(run, cfg)
    rows = chart_rows(workspace, "visual_cohorts").query("view == 'overall'")
    candidates = workspace["visuals"]["visual_candidates"]
    assert rows.candidate_count.sum() == len(run.tables["canonical"]["bet_facts"])
    for row in rows.itertuples():
        eligible = candidates.loc[
            candidates.diagnostic_eligible
            & candidates.execution_status.eq(row.execution_status)
            & candidates["product"].eq(row.product)
        ]
        assert row.eligible_count == len(eligible)
        if len(eligible):
            assert row.reported_profit_usd == pytest.approx(eligible.profit.sum())

    bands = chart_rows(
        matched_workspace,
        "visual_cohorts",
        saved="first",
        mode="real_money",
        selections={"advertised_ev_band": ["[4.0, 5.0)"]},
    )
    assert set(bands.view) == {"ev_bucket", "liquidity_ev"}
    assert bands.eligible_count.tolist() == [1, 1]
    assert bands.reported_profit_usd.tolist() == [-45, -45]
    assert chart_rows(
        matched_workspace, "visual_cohorts", selections={"sport": ["basketball"], "league": ["NBA"]}
    ).empty  # Individually published sport and league rows cannot form a new intersection.
