"""Interactive charts over the existing source-calendar publication."""

import json

import altair as alt

from oddsjam_ev.dashboard.decision_charts import COLORS, data

PERIOD_METRICS = {
    "cumulative_attributed_reported_profit_usd": ("Attributed reported profit (USD)", "$,.2f"),
    "cumulative_attributed_fixed_unit_notional_profit_usd": (
        "Attributed fixed-unit notional profit (USD)",
        "$,.2f",
    ),
    "candidate_count": ("Recorded candidates", ",d"),
    "largest_wager_stake_share": ("Largest wager share of eligible stake", ".1%"),
}
PERIOD_HOVER = {
    "series": "Published series",
    "start_date": "Source period start",
    "end_date": "Source period end (exclusive)",
    "period_status": "Observation",
    "boundary": "Period position",
    "coverage": "Calendar coverage",
}
PERIOD_COUNTS = {
    "candidate_count": "Recorded candidates",
    "eligible_count": "Eligible wagers",
    "event_proxy_groups": "Eligible event groups",
    "eligible_stake_usd": "Eligible stake (USD)",
    "reported_profit_usd": "Reported profit in period (USD)",
}
ACTIVITY_HOVER = {
    "series": "Published series",
    "activity_label": "Source clock bucket",
    "logged_candidate_count": "Recorded candidates",
    "active_source_day_denominator": "Active source days",
    "mean_candidates_per_active_source_day": "Mean candidates per active source day",
}
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def period_frame(rows):
    frame = rows.copy()
    frame["start_date"] = frame.period_start.str[:10]
    frame["end_date"] = frame.period_end_exclusive.str[:10]
    frame["date_axis"] = frame.start_date + "T00:00:00Z"
    frame["boundary"] = frame.boundary_period.map(
        {True: "Boundary · possibly partial", False: "Interior"}
    )
    frame["coverage"] = "Unknown"
    frame["period_status"] = frame.period_status.map(
        {"observed": "Observed", "unobserved_coverage_unknown": "Unobserved"}
    )
    return frame


def activity_frame(rows):
    frame = rows.copy()
    categories = frame.category_json.map(json.loads)
    frame["weekday"] = categories.map(
        lambda category: WEEKDAYS[category["source_weekday"]]
        if "source_weekday" in category
        else None
    )
    frame["hour"] = categories.map(
        lambda category: f"{category['source_hour']:02d}:00" if "source_hour" in category else None
    )
    frame["activity_label"] = [
        " · ".join(value for value in values if value is not None)
        for values in zip(frame.weekday, frame.hour, strict=True)
    ]
    return frame


def _pick():
    return alt.selection_point(
        name="calendar_pick", fields=["calendar_key"], toggle=False, clear=False
    )


def period_chart(frame, metric):
    label, number_format = PERIOD_METRICS[metric]
    fields = list(
        dict.fromkeys(
            [
                "date_axis",
                "calendar_key",
                *PERIOD_HOVER,
                *PERIOD_COUNTS,
                metric,
            ]
        )
    )
    pick = _pick()
    series = alt.selection_point(name="calendar_series", fields=["series"], bind="legend")
    base = alt.Chart(data(frame, fields)).encode(
        x=alt.X(
            "date_axis:T",
            title="Literal source date",
            scale=alt.Scale(type="utc"),
            axis=alt.Axis(format="%b %d, %Y"),
        ),
        y=alt.Y(metric + ":Q", title=label, axis=alt.Axis(format=number_format)),
        color=alt.Color("series:N", title="Select series", scale=alt.Scale(range=COLORS)),
        tooltip=[
            *[alt.Tooltip(field + ":N", title=title) for field, title in PERIOD_HOVER.items()],
            *[
                alt.Tooltip(
                    field + ":Q", title=title, format="$,.2f" if field.endswith("_usd") else ",d"
                )
                for field, title in PERIOD_COUNTS.items()
                if field != metric
            ],
            alt.Tooltip(metric + ":Q", title=label, format=number_format),
        ],
    )
    if metric.startswith("cumulative_"):
        line = (
            base.mark_line(invalid="break-paths-show-domains")
            .encode(opacity=alt.condition(series, alt.value(0.75), alt.value(0.08)))
            .add_params(series)
        )
    points = (
        base.mark_point(filled=True, size=75)
        .encode(
            opacity=alt.condition(series & pick, alt.value(1), alt.value(0.18)),
            shape=alt.Shape("boundary:N", title="Period position"),
        )
        .add_params(pick)
    )
    chart = line + points if metric.startswith("cumulative_") else points.add_params(series)
    return chart.properties(height=310).interactive()


def activity_chart(frame, view):
    pick = _pick()
    mean = "mean_candidates_per_active_source_day"
    base = alt.Chart(data(frame, ["calendar_key", "weekday", "hour", *ACTIVITY_HOVER])).encode(
        opacity=alt.condition(pick, alt.value(1), alt.value(0.2)),
        tooltip=[
            alt.Tooltip(
                field + (":N" if field in {"series", "activity_label"} else ":Q"),
                title=label,
                format=".2f" if field == mean else alt.Undefined,
            )
            for field, label in ACTIVITY_HOVER.items()
        ],
    )
    if view == "weekday_hour":
        chart = base.mark_rect().encode(
            x=alt.X("hour:O", title="Literal source hour"),
            y=alt.Y("weekday:O", title=None, sort=WEEKDAYS),
            color=alt.Color(mean + ":Q", title="Candidates per active day"),
        )
    else:
        bucket = "weekday" if view == "weekday" else "hour"
        chart = base.mark_bar(color=COLORS[0]).encode(
            x=alt.X(
                bucket + ":O",
                title=f"Source {bucket}",
                sort=WEEKDAYS if bucket == "weekday" else "ascending",
            ),
            y=alt.Y(mean + ":Q", title="Candidates per active day"),
        )
    return chart.add_params(pick).properties(height=260)
