"""Accessible inspection over one selected published diagnostic."""

import pandas as pd
import streamlit as st

from oddsjam_ev.dashboard import decision_charts as charts
from oddsjam_ev.dashboard.diagnostic_selection import cohort_candidates, cohort_keys
from oddsjam_ev.dashboard.labels import local_time, money, percent
from oddsjam_ev.dashboard.pages.task_shell import evidence_table

SELECTION = "diagnostic_cohort_selection"
CONTEXT = "diagnostic_cohort_context"
REVISION = "diagnostic_cohort_revision"


def invalidate():
    if st.session_state.pop(CONTEXT, None) is not None:
        _reset()


def _reset():
    # Send an explicit empty value so the browser clears its displayed choice.
    st.session_state[SELECTION] = None
    st.session_state[REVISION] = st.session_state.get(REVISION, 0) + 1


def _accept_mark(chart_key, options):
    event = st.session_state[chart_key].selection.get("cohort_pick", [])
    if len(event) == 1 and event[0].get("cohort_key") in options:
        st.session_state[SELECTION] = event[0]["cohort_key"]


def _candidate_details(workspace, row):
    candidates = cohort_candidates(workspace["visuals"], row)
    if candidates is None:
        st.warning("Candidate details are unavailable for this exact published cohort.")
        return
    st.caption(
        f"{len(candidates):,} recorded candidates · {int(row['eligible_count']):,} eligible "
        f"· {int(row['ev_matched_count']):,} EV-matched · {int(row['joint_matched_count']):,} jointly matched."
    )
    columns = {
        "bet_id": "Candidate ID",
        "game_id": "Source event",
        "sportsbook": "Platform",
        "diagnostic_eligible": "Eligible",
        "ev_matched": "EV matched",
        "joint_matched": "EV and closing matched",
    }
    visible = candidates[list(columns)].rename(columns=columns)
    evidence_table(visible, 20)
    st.download_button(
        "Download exact cohort candidates",
        visible.to_csv(index=False),
        file_name="published-cohort-candidates.csv",
        mime="text/csv",
        on_click="ignore",
    )


def _chart_table(rows, equal, family):
    table = rows[["selection_label", "eligible_count", "event_proxy_groups"]].rename(
        columns={
            "selection_label": "Published cohort",
            "eligible_count": "Eligible wagers",
            "event_proxy_groups": "Eligible event groups",
        }
    )
    if family == "group":
        for field, label in charts.GROUP_METRICS.items():
            table[label] = rows[field].map(money if field == "reported_profit_usd" else percent)
    elif family == "bands":
        matched = pd.DataFrame(
            [charts.bucket_values(row, equal) for row in rows.to_dict("records")],
            index=rows.index,
        )
        table["Comparison sample"] = matched.basis.where(
            matched.matched_wagers.gt(0), "Unavailable"
        )
        table["Matched wagers"] = matched.matched_wagers
        table["Eligible wagers matched"] = matched.matched_coverage.map(percent)
        table["Matched return"] = matched.matched_return.map(percent)
        table["Matched advertised EV"] = matched.advertised_ev.map(percent)
        table["Closing-reference EV estimate"] = matched.closing_ev.map(percent)
        table["Reported profit (USD)"] = rows.reported_profit_usd.map(money)
    else:
        table["Matched wagers"] = rows.ev_matched_count
        table["Eligible wagers matched"] = rows.ev_eligible_coverage_rate.map(percent)
        returns = rows["ev_matched_equal_stake_return" if equal else "ev_matched_roi"]
        ev = rows[
            "ev_mean_advertised_ev_fraction" if equal else "ev_weighted_advertised_ev_fraction"
        ]
        table["Matched return"] = returns.map(percent)
        table["Matched advertised EV"] = ev.map(percent)
        if family == "scatter":
            table["Return minus EV (pp)"] = (returns - ev).map(
                lambda v: f"{100 * v:+.2f}" if pd.notna(v) else "Unavailable"
            )
    return table


def render(workspace, rows, readiness, *, context, family, equal, builder, metric_min):
    rows = charts.cohorts(rows.reset_index(drop=True))
    rows["cohort_key"] = cohort_keys(rows)
    label = rows["filter_label"].fillna(rows.label) if "filter_label" in rows else rows.label
    rows["selection_label"] = label + " · " + rows.population
    duplicates = rows.selection_label.duplicated(keep=False)
    rows.loc[duplicates, "selection_label"] += " · " + rows.loc[duplicates, "cohort_key"].str[:8]
    options = dict(zip(rows.cohort_key, rows.selection_label, strict=True))
    run = st.session_state.published_run
    pin = (
        run.result["run_id"],
        workspace["manifests"]["visuals"]["publication_id"],
        st.session_state.get("workspace_chart_revision", 0),
        context,
        tuple(options),
    )
    if st.session_state.get(CONTEXT) != pin:
        _reset()
        st.session_state[CONTEXT] = pin
    cutoff = local_time(
        run.result["specification"]["as_of"],
        st.session_state.get("dashboard_display_timezone", "America/Chicago"),
    )
    st.caption(f"Published report {run.result['run_id'][:8]} · Analysis cutoff {cutoff}.")
    st.caption(
        f"Display minimum {metric_min:,} eligible wagers per cohort. "
        "Sample and source coverage describe the recorded data."
    )
    if rows.empty:
        st.info("No exact published cohort meets these selections and the display minimum.")
    else:
        if family == "bands":
            st.caption(
                "Return and advertised EV use the same matched wagers in each band. Where a "
                "closing-reference estimate appears, all three marks use the joint sample. "
                "Volume and reported profit use all eligible wagers in the band."
            )
            if not rows.joint_matched_count.gt(0).any():
                st.info("Closing-reference EV estimate unavailable for the displayed cohorts.")
        if family == "scatter":
            st.caption(
                "The diagonal marks equal advertised EV and historical return. "
                "The signed gap describes the matched historical sample."
            )
        if family == "group":
            st.caption("Grouped profit and returns use all eligible wagers in each group.")
        st.caption("Select a chart mark or use the cohort menu to inspect its recorded candidates.")
        st.button("Clear chart selection", on_click=_reset)
        selection = st.selectbox(
            "Inspect a published cohort",
            options,
            index=None,
            format_func=options.__getitem__,
            placeholder="Choose a cohort",
            key=SELECTION,
        )
        revision = st.session_state[REVISION]
        groups = (
            [("", rows)] if family == "scatter" else list(rows.groupby("population", sort=True))
        )
        for index, (name, part) in enumerate(groups):
            chart = builder(part)
            if chart is None:
                continue
            if name:
                st.caption(name)
            chart_key = f"diagnostic_cohort_chart_{revision}_{index}"
            st.altair_chart(
                chart,
                width="stretch",
                key=chart_key,
                selection_mode=["cohort_pick"],
                on_select=lambda key=chart_key: _accept_mark(key, options),
            )
        if selection in options:
            row = rows.loc[rows.cohort_key.eq(selection)].iloc[0]
            st.markdown("**Recorded candidates for the selected cohort**")
            st.write(options[selection])
            _candidate_details(workspace, row)
    with st.expander("Accessible chart data & coverage"):
        if len(rows):
            evidence_table(_chart_table(rows, equal, family), 50)
            st.download_button(
                "Download displayed chart data",
                rows.drop(columns=["cohort_key", "selection_label", "label", "population"]).to_csv(
                    index=False
                ),
                file_name="published-chart-rows.csv",
                mime="text/csv",
                on_click="ignore",
            )
        evidence_table(
            readiness[
                [
                    "execution_status",
                    "product",
                    "status",
                    "supported_candidates",
                    "denominator_candidates",
                ]
            ].rename(
                columns={
                    "execution_status": "Funding",
                    "product": "Product",
                    "status": "Source readiness",
                    "supported_candidates": "Supported candidates",
                    "denominator_candidates": "Scope candidates",
                }
            ),
            50,
        )
