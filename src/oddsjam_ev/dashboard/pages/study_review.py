"""Linked descriptive trends and pinned review evidence for an exact study version."""

import json

import altair as alt
import pandas as pd
import streamlit as st

from oddsjam_ev.analysis.study_trends import (
    applied_observations,
    daily_trends,
    paper_observations,
    window_summary,
)

ACTIVITY = {
    "captured": "Captured",
    "quote_available": "Checked available",
    "pending": "Pending at cutoff",
    "reviewed": "Operator decision recorded",
}
RETURNS = {"weighted_roi": "Stake-weighted ROI", "equal_stake_return": "Equal-stake return"}
SUPPORT = {"settled_wagers": "Settled wagers", "event_groups": "Settled event groups"}


def render(mode, limit):
    """Offer only versions already verified by Active studies attachments."""
    paper = st.session_state.get("prospective_report_snapshot")
    lifecycle = st.session_state.get("lifecycle_report_snapshot")
    definitions = st.session_state.get("paper_definition_snapshot") or {}
    product = st.session_state.get("filter_product", "all")
    published = (
        set(paper["tables"]["prospective_reviews"].definition_version_id)
        if paper and "prospective_reviews" in paper["tables"]
        else set()
    )
    studies = {
        event["version_id"]: event
        for event in definitions.get("events", [])
        if event["version_id"] in published
        and (mode == "all" or event["source"]["historical_funding"] == mode)
        and (product == "all" or event["source"]["product"] == product)
    }
    periods = (
        {row.application_id: row for row in lifecycle["confirmed_periods"].itertuples()}
        if lifecycle
        else {}
    )
    sources = (["Paper study"] if studies else []) + (
        ["Confirmed configuration"] if periods else []
    )
    if not sources:
        st.info("Attach a matching prospective or lifecycle publication to inspect trends.")
        return
    source = st.radio("Evidence source", sources, horizontal=True)
    if source == "Paper study":
        _paper_review(paper, lifecycle, studies, limit)
    else:
        _applied_review(lifecycle, periods, limit)


def _paper_review(report, lifecycle, studies, limit):
    identity = st.selectbox(
        "Study version",
        list(studies),
        format_func=lambda v: f"{studies[v]['protocol']['name']} · v{studies[v]['version']}",
    )
    event = studies[identity]
    plan = event["protocol"]
    st.caption(f"Paper TEST · {event['test_key']} · version {identity[:12]}")
    arm = st.radio(
        "Study population",
        ["parent", "subgroup", "complement"],
        format_func=str.title,
        horizontal=True,
    )
    spec = report["manifest"]["specification"]
    st.caption("Standardized hypothetical paper stake · report cutoff (UTC) " + spec["as_of"])
    rows = paper_observations(report, identity, arm)
    _trends(rows, spec["as_of"], plan["planned_start_utc"], identity, limit)

    st.subheader("Support and review")
    metrics = report["tables"]["prospective_metrics"]
    metrics = metrics.loc[
        metrics.definition_version_id.eq(identity)
        & metrics.cohort.eq("all_captured_hypothetical")
        & metrics.arm.ne("parent")
    ]
    st.caption("Protocol thresholds and support use both arms and the entire pinned report.")
    for row in metrics.itertuples():
        st.write(
            f"{row.arm.title()} · {row.settled_wagers}/{plan['min_wagers_per_arm']} settled wagers · "
            f"{row.event_groups}/{plan['min_event_groups_per_arm']} event groups · "
            f"{row.pending} pending"
        )
    reviews = report["tables"]["prospective_reviews"]
    reviews = reviews.loc[reviews.definition_version_id.eq(identity)]
    if not reviews.empty:
        blockers = json.loads(reviews.iloc[0].blockers_json)
        if blockers:
            st.write("Outstanding evidence · " + ", ".join(s.replace("_", " ") for s in blockers))
    events = {
        e["event_id"]: e for e in spec["events"] if e["experiment_id"] in set(reviews.experiment_id)
    }
    st.table(
        [
            {
                "Scheduled (UTC)": row.scheduled_review_utc,
                "Status": "Recorded"
                if row.review_recorded
                else "Due"
                if row.review_due
                else "Scheduled",
                "Recorded rationale": events.get(row.review_event_id, {}).get("rationale", ""),
                "Notes": events.get(row.review_event_id, {}).get("payload", {}).get("notes", ""),
            }
            for row in reviews.head(limit).itertuples()
        ],
        hide_index=True,
    )
    operational = [
        {
            "Recorded (UTC)": event["recorded_at"],
            "Action": "Protocol deviation" if event["kind"] == "DEVIATION" else "Operational pause",
            "Rationale": event["rationale"],
        }
        for event in events.values()
        if event["kind"] == "DEVIATION"
        or (event["kind"] == "TRANSITION" and event["payload"]["to_status"] == "PAUSED")
    ]
    if operational:
        st.write("**Operational history**")
        st.table(operational[-limit:], hide_index=True)
    amendments = [
        {
            "Recorded (UTC)": entry["recorded_at"],
            "Evidence": "Settlement" if entry["kind"] == "SETTLE" else "Scheduled review",
            "Reason": entry["payload"]["correction_reason"],
        }
        for entry in events.values()
        if (entry["kind"] == "SETTLE" and entry["payload"].get("supersedes_event_id"))
        or (entry["kind"] == "REVIEW" and entry["payload"].get("supersedes_review_event_id"))
    ]
    if amendments:
        with st.expander("Recorded evidence amendments"):
            st.table(amendments[-limit:], hide_index=True)
    with st.expander("Predeclared review and stop criteria"):
        for action, reason in plan["review_criteria"].items():
            st.write(f"**{action.title()}** · {reason}")
        for reason in plan["stop_rules"]:
            st.write(reason)
    _lifecycle_review(lifecycle, identity, limit)


def _lifecycle_review(report, identity, limit):
    decisions = [
        event
        for event in (report or {}).get("decisions", [])
        if event["payload"]["source"]["definition_version_id"] == identity
    ]
    st.write("**Lifecycle review decisions**")
    if decisions:
        st.table(
            [
                {
                    "Recorded (UTC)": e["recorded_at"],
                    "Action": e["payload"]["action"].title(),
                    "Reviewer": e["actor"],
                    "Rationale": e["rationale"],
                }
                for e in decisions[-limit:]
            ],
            hide_index=True,
        )
    else:
        st.caption("No lifecycle review decision is linked in the selected publication.")
    assessments = [
        (e, result)
        for e in (report or {}).get("evaluations", [])
        for result in e["payload"]["assessment"]["results"]
        if result["definition_version_id"] == identity
    ]
    st.write("**Terminal assessment and uncertainty**")
    if not assessments:
        st.info("No fixed terminal assessment is attached for this version.")
    for event, assessment in assessments:
        family = event["payload"]["assessment"]
        with st.expander(
            f"Recorded terminal assessment · {family['family_size']} corrected claims"
        ):
            st.caption("Recorded (UTC) · " + event["recorded_at"])
            st.caption("Published intervals are marginal. The full registered family is preserved.")
            st.json({"version_result": assessment, "family_hypotheses": family["hypotheses"]})
    st.caption(
        "Use scheduled and lifecycle review records for conclusions. The trend window only summarizes recorded evidence."
    )


def _applied_review(report, periods, limit):
    identity = st.selectbox(
        "Applied configuration period",
        list(reversed(periods)),
        format_func=lambda v: f"{periods[v].filter_id} · {periods[v].configuration_sha256[:12]} · "
        f"{periods[v].effective_from}",
    )
    period = periods[identity]
    st.caption(f"{period.status} · {period.origin.replace('_', ' ').title()} · {identity[:12]}")
    execution = st.radio(
        "Monitoring population",
        ["paper", "operator_reported_real_money"] if period.status == "PROD" else ["paper"],
        format_func={
            "paper": "Paper monitoring",
            "operator_reported_real_money": "Reported funded executions",
        }.get,
        horizontal=True,
    )
    spec = report["manifest"]["specification"]
    st.caption("All confirmed filters · lifecycle cutoff (UTC) " + spec["as_of"])
    st.caption(
        "Application window (UTC) · "
        + period.effective_from
        + " to "
        + (period.effective_until or "open")
    )
    _trends(
        applied_observations(report, identity, execution),
        spec["as_of"],
        period.effective_from,
        identity,
        limit,
    )
    reviews = [
        e for e in report["monitoring_reviews"] if e["payload"]["application_id"] == identity
    ]
    st.subheader("Monitoring review")
    if reviews:
        st.table(
            [
                {
                    "Recorded (UTC)": e["recorded_at"],
                    "Action": e["payload"]["action"].title(),
                    "Rationale": e["rationale"],
                }
                for e in reviews[-limit:]
            ],
            hide_index=True,
        )
    else:
        st.caption("No monitoring review is recorded for this application period.")
    if period.pilot_expires_at:
        st.caption("Declared pilot expiry (UTC) · " + period.pilot_expires_at)
    st.caption("External application and later operational reviews are separate evidence.")


def _trends(rows, cutoff, start_at, identity, limit):
    if rows.empty:
        st.info("No observations are recorded for this version and population.")
        return
    end = pd.Timestamp(cutoff).tz_convert("UTC").normalize()
    lower = min(
        rows.observation_day.min(),
        pd.Timestamp(start_at).tz_convert("UTC").normalize(),
        end,
    )
    start = rows.observation_day.min()
    dates = st.date_input(
        "Trend window (UTC, inclusive)",
        value=(min(start, end).date(), end.date()),
        min_value=lower.date(),
        max_value=end.date(),
        key=f"study-trend-window-{identity}-{cutoff}",
    )
    if len(dates) != 2:
        st.info("Choose both dates to apply the same window to all trends.")
        return
    first, last = (pd.Timestamp(date, tz="UTC") for date in dates)
    span = last - first + pd.Timedelta(days=1)
    prior = first - span
    st.caption(
        "Capture uses observation dates. Economics use recording dates for the latest settlement "
        "evidence at the publication cutoff. Corrections appear on their recording date. "
        "Reported funded economics are not a settlement-ordered account balance."
    )
    activity, outcomes = daily_trends(rows, first, last)
    st.subheader("Capture and availability")
    st.caption("Coverage describes recorded observations. The total opportunity count is unknown.")
    _chart(activity, ACTIVITY, first, last, "Observations", bars=True)
    st.subheader("Economics and event support")
    if outcomes.empty:
        st.info("No eligible settled returns were recorded in this window.")
    else:
        _chart(
            outcomes, {"cumulative_profit_usd": "Cumulative profit"}, first, last, "Profit (USD)"
        )
        _chart(outcomes, RETURNS, first, last, "Return", percent=True)
        _chart(outcomes, SUPPORT, first, last, "Support")
        _chart(
            outcomes,
            {"largest_event_stake_share": "Largest event stake share"},
            first,
            last,
            "Stake share",
            percent=True,
        )
    st.caption(
        "Expected outcomes require a pinned expectation. This publication does not provide one."
    )
    st.subheader("Window comparison")
    st.caption(f"Previous window (UTC) · {prior.date()} to {(first - pd.Timedelta(days=1)).date()}")
    summaries = (
        pd.DataFrame(
            {
                "Selected window": window_summary(rows, first, last),
                "Previous window": window_summary(rows, prior, first - pd.Timedelta(days=1)),
            }
        )
        .rename_axis("Measure")
        .reset_index()
    )
    for col in ("Selected window", "Previous window"):
        summaries[col] = [
            "Unavailable"
            if pd.isna(value)
            else f"{value:.2%}"
            if measure in {"Stake-weighted ROI", "Equal-stake return", "Largest event stake share"}
            else f"${value:,.2f}"
            if measure.endswith("(USD)")
            else f"{value:,.0f}"
            for value, measure in zip(summaries[col], summaries.Measure, strict=True)
        ]
    st.table(summaries, hide_index=True)
    captured = rows.loc[rows.observation_day.between(first, last)]
    if not captured.empty:
        for by, label in (("venue", "Venue"), ("market", "Market")):
            values = captured[by].fillna("Unknown")
            st.write(f"**{label} coverage**")
            st.table(
                values.value_counts().rename_axis(label).reset_index(name="Captured").head(limit),
                hide_index=True,
            )


def _chart(frame, fields, first, last, axis, *, percent=False, bars=False):
    if frame.empty:
        return
    available = {key: name for key, name in fields.items() if key in frame}
    thin = frame[["day", *available]].rename(columns=available)
    series = thin.melt(id_vars="day", var_name="Measure", value_name="Value").dropna()
    series["day"] = series.day.dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    figure = alt.Chart(alt.InlineData(values=series.to_dict("records"))).encode(
        x=alt.X(
            "day:T",
            title="UTC date",
            scale=alt.Scale(type="utc", domain=[first, last + pd.Timedelta(days=1)]),
        ),
        y=alt.Y(
            "Value:Q", title=axis, axis=alt.Axis(format=".0%" if percent else "~s"), stack=None
        ),
        color=alt.Color("Measure:N", title=None),
        tooltip=[
            alt.Tooltip("utcyearmonthdate(day):T", title="UTC date"),
            alt.Tooltip("Measure:N"),
            alt.Tooltip("Value:Q", format=".2%" if percent else ",.2f"),
        ],
    )
    if bars:
        figure = figure.mark_bar().encode(xOffset=alt.XOffset("Measure:N"))
    else:
        figure = figure.mark_line(point=True)
    st.altair_chart(figure.properties(height=165), width="stretch")
