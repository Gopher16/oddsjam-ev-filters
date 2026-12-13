"""Explore source-calendar periods and inspect their recorded membership."""

import pandas as pd
import streamlit as st

from oddsjam_ev.dashboard import calendar_charts as charts
from oddsjam_ev.dashboard.calendar_queries import calendar_keys, calendar_members
from oddsjam_ev.dashboard.labels import PRODUCTS, local_time, money, percent, pretty
from oddsjam_ev.dashboard.pages.task_shell import evidence_table
from oddsjam_ev.dashboard.queries import MODE_LABELS

SELECTION = "diagnostic_calendar_selection"
CONTEXT = "diagnostic_calendar_context"
REVISION = "diagnostic_calendar_revision"


def _reset():
    st.session_state[SELECTION] = None
    st.session_state[REVISION] = st.session_state.get(REVISION, 0) + 1


def invalidate():
    if st.session_state.pop(CONTEXT, None) is not None:
        _reset()


def _accept_mark(key, options):
    event = st.session_state[key].selection.get("calendar_pick", [])
    if len(event) == 1 and event[0].get("calendar_key") in options:
        st.session_state[SELECTION] = event[0]["calendar_key"]


def _cohort_details(workspace, row, activity):
    if not activity and row["period_status"] == "unobserved_coverage_unknown":
        st.info(f"No observations were published for {row['selection_label']}.")
        return
    candidates = calendar_members(workspace["visuals"], row, activity=activity)
    if candidates is None:
        st.info("An exact recorded cohort is unavailable for this selection.")
        return
    heading = "Filter investigation" if row["scope_kind"] == "filter" else "Calendar investigation"
    with st.expander(heading, expanded=True):
        st.write(f"{row['period_label']} · {row['series']}")
        if activity:
            st.caption(
                f"{int(row['logged_candidate_count']):,} recorded candidates on "
                f"{int(row['active_source_day_denominator']):,} active source days in this bucket."
            )
        else:
            st.caption(
                f"{int(row['candidate_count']):,} recorded candidates · "
                f"{int(row['eligible_count']):,} eligible wagers · {row['boundary']}."
            )
            st.write(
                f"Eligible stake {money(row['eligible_stake_usd'])} · "
                f"Reported profit {money(row['reported_profit_usd'])} · "
                f"Largest wager share {percent(row['largest_wager_stake_share'])}."
            )
        fields = {
            "bet_id": "Candidate ID",
            "source_date": "Source date",
            "sportsbook": "Platform",
            "game_id": "Source event",
            "diagnostic_eligible": "Eligible",
        }
        visible = candidates.rename(columns=fields)[list(fields.values())]
        evidence_table(visible, 20)
        st.download_button(
            "Download exact calendar cohort",
            visible.to_csv(index=False),
            file_name="published-calendar-candidates.csv",
            mime="text/csv",
            on_click="ignore",
        )


def _series(frame, run):
    filters = {
        f["id"]: f["name"]
        for f in run.manifests["canonical"]["specification"]["filter_registry"]["filters"]
    }
    label = frame.execution_status.map(MODE_LABELS) + " · " + frame["product"].map(PRODUCTS)
    saved = frame.filter_id.map(filters).fillna(frame.filter_id)
    label = label.where(saved.isna(), saved.fillna("") + " · " + label)
    if "platform" in frame:
        label = (
            frame.platform.map(
                lambda value: "All platforms" if pd.isna(value) else pretty(value, "sportsbook")
            )
            + " · "
            + label
        )
    return label


def _table(rows, activity, metric):
    if activity:
        return rows[list(charts.ACTIVITY_HOVER)].rename(columns=charts.ACTIVITY_HOVER)
    names = charts.PERIOD_HOVER | charts.PERIOD_COUNTS
    frame = rows[list(names)].rename(columns=names)
    for key, title in charts.PERIOD_COUNTS.items():
        frame[title] = rows[key].map(
            money
            if key.endswith("_usd")
            else lambda v: "Unavailable" if pd.isna(v) else f"{int(v):,}"
        )
    if metric not in charts.PERIOD_COUNTS:
        label, _ = charts.PERIOD_METRICS[metric]
        frame[label] = rows[metric].map(percent if metric == "largest_wager_stake_share" else money)
    return frame


def render(workspace, rows, readiness, *, context, metric=None, activity_view=None):
    activity = activity_view is not None
    if rows.empty:
        invalidate()
        st.info("No exact published observations are available for this scope and view.")
        return

    run = st.session_state.published_run
    rows = rows.assign(calendar_key=calendar_keys(rows, activity), series=_series(rows, run))
    frame = charts.activity_frame(rows) if activity else charts.period_frame(rows)
    if activity:
        interval = frame.activity_label
    else:
        frame = frame.sort_values(["start_date", "series"])
        start = pd.to_datetime(frame.start_date)
        if frame.resolution.iloc[0] == "D":
            interval = start.dt.strftime("%b %d, %Y")
        elif frame.resolution.iloc[0] == "M":
            interval = start.dt.strftime("%B %Y")
        else:
            last = pd.to_datetime(frame.end_date) - pd.Timedelta(days=1)
            interval = start.dt.strftime("%b %d, %Y") + " – " + last.dt.strftime("%b %d, %Y")
    frame["period_label"] = interval
    if not activity:
        interval = interval.where(frame.observation.ne("Unobserved"), interval + " · Unobserved")
    frame["selection_label"] = (
        interval + " · " + frame.series if frame.series.nunique() > 1 else interval
    )
    options = dict(zip(frame.calendar_key, frame.selection_label, strict=True))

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
        run.result["specification"]["as_of"], st.session_state.dashboard_display_timezone
    )
    st.caption(f"Published report {pin[0][:8]} · Analysis cutoff {cutoff}.")
    if activity:
        st.caption(
            "Activity counts use the recorded source weekday and hour. Each mean divides "
            "by the distinct source dates with observations in that bucket. Clock coverage "
            "and source timezone may be unknown."
        )
    else:
        st.caption(
            "Periods use literal source dates. First and last periods may be partial. "
            "Gaps indicate unobserved periods. A published zero is an observed amount. "
            "These charts describe source-calendar attribution. Settlement order and cash balances require separate evidence."
        )
        if metric.endswith("_notional_profit_usd"):
            sizes = rows.fixed_unit_usd.dropna().unique()
            if len(sizes) == 1:
                st.caption(f"Published notional unit · {money(sizes[0])} per eligible wager.")
        if metric == "largest_wager_stake_share":
            st.caption(
                "Concentration measures the largest wager's share of recorded eligible stake in each period."
            )
    st.caption(
        "Click a chart mark or choose a period to see its recorded wagers. "
        "Choose Weekly or Monthly above for fewer periods."
        if not activity
        else "Click a chart mark or choose a bucket to see its recorded wagers."
    )
    st.button("Clear calendar selection", on_click=_reset)
    selection = st.selectbox(
        "Inspect a published activity bucket" if activity else "Inspect a published period",
        options,
        index=None,
        format_func=options.__getitem__,
        placeholder="Choose an activity bucket" if activity else "Choose a period",
        key=SELECTION,
    )

    revision = st.session_state[REVISION]
    panels = frame.groupby("series", sort=True) if activity else [("", frame)]
    for i, (series, part) in enumerate(panels):
        key = f"diagnostic_calendar_chart_{revision}_{i}"
        if activity:
            st.caption(series)
        st.altair_chart(
            charts.activity_chart(part, activity_view)
            if activity
            else charts.period_chart(part, metric),
            width="stretch",
            key=key,
            selection_mode=["calendar_pick"],
            on_select=lambda key=key: _accept_mark(key, options),
        )
    if selection in options:
        _cohort_details(workspace, frame.loc[frame.calendar_key.eq(selection)].iloc[0], activity)

    with st.expander("Accessible calendar data & coverage"):
        evidence_table(_table(frame, activity, metric), 50)
        st.download_button(
            "Download published calendar rows",
            rows.drop(columns=["series"]).to_csv(index=False),
            file_name="published-calendar-rows.csv",
            mime="text/csv",
            on_click="ignore",
        )
        evidence_table(
            readiness[
                ["execution_status", "product", "supported_candidates", "denominator_candidates"]
            ].rename(
                columns={
                    "execution_status": "Funding",
                    "product": "Product",
                    "supported_candidates": "Supported candidates",
                    "denominator_candidates": "Scope candidates",
                }
            ),
            25,
        )
