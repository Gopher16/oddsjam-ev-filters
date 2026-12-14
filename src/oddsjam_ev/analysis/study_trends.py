"""Descriptive trends replayed from exact, verified monitoring publications."""

from collections import defaultdict

import pandas as pd

ELIGIBLE_RESULTS = {"won", "lost", "push"}


def paper_observations(report, version, arm):
    """Select one frozen paper population and recover its recorded evidence clocks."""
    tables = report["tables"]
    source = tables["prospective_observations"]
    rows = source.loc[source.definition_version_id.eq(version)]
    if arm != "parent":
        rows = rows.loc[rows.arm.eq(arm)]
    versions = set(rows.experiment_id)
    events = [
        e for e in report["manifest"]["specification"]["events"] if e["experiment_id"] in versions
    ]
    captured = {
        (e["experiment_id"], e["payload"]["enrollment_id"]): e["payload"]["feature_values"]
        for e in events
        if e["kind"] == "ENROLL"
    }
    features = [captured[(row.experiment_id, row.enrollment_id)] for row in rows.itertuples()]
    decisions = tables.get("prospective_operator_decisions")
    decided = set(decisions.decision_event_id) if decisions is not None else None
    decision_keys = {
        (e["experiment_id"], e["payload"]["enrollment_id"])
        for e in events
        if decided is not None and e["event_id"] in decided
    }
    result = rows.rename(
        columns={"paper_stake_usd": "stake_usd", "paper_profit_usd": "profit_usd"}
    ).assign(
        quote_available=rows.original_quote_available,
        venue=[item.get("sportsbook") for item in features],
        market=[item.get("market_family") for item in features],
        reviewed=[
            (row.experiment_id, row.enrollment_id) in decision_keys if decided is not None else None
            for row in rows.itertuples()
        ],
    )
    return _with_evidence_dates(result, events)


def applied_observations(report, application, execution_mode):
    """Select one application and funding mode, respecting its published period mask."""
    source = report["monitoring_observations"]
    rows = source.loc[
        source.application_id.eq(application)
        & source.execution_mode.eq(execution_mode)
        & source.eligible_period
    ].assign(venue=None, market=None, reviewed=None)
    rows["quote_available"] = rows.availability_status.eq("checked_available")
    return _with_evidence_dates(rows, report["manifest"]["specification"]["events"])


def _with_evidence_dates(rows, events):
    settlements = {e["event_id"]: e["recorded_at"] for e in events if e["kind"] == "SETTLE"}
    return rows.assign(
        observation_day=pd.to_datetime(rows.observed_at_utc, utc=True, format="mixed").dt.floor(
            "D"
        ),
        settlement_day=pd.to_datetime(
            rows.settlement_event_id.map(settlements), utc=True, format="mixed"
        ).dt.floor("D"),
    )


def _eligible(rows):
    return rows.loc[
        rows.result.isin(ELIGIBLE_RESULTS)
        & rows.settlement_day.notna()
        & rows.profit_usd.notna()
        & rows.unit_return.notna()
    ]


def _window(rows, day_column, start, end):
    return rows.loc[rows[day_column].between(start, end)]


def window_summary(rows, start, end):
    """Summarize activity and economics on their respective UTC date bases."""
    observed = _window(rows, "observation_day", start, end)
    settled = _window(_eligible(rows), "settlement_day", start, end)
    stake = settled.stake_usd.sum()
    groups = settled.groupby(["event_namespace", "event_id"]).stake_usd.sum()
    return {
        "Captured": len(observed),
        "Checked available": int(observed.quote_available.sum()),
        "Pending as of cutoff": int(observed.result.eq("pending").sum()),
        "Settled wagers": len(settled),
        "Settled event groups": len(groups),
        "Paper or reported profit (USD)": float(settled.profit_usd.sum()) if stake else None,
        "Stake-weighted ROI": float(settled.profit_usd.sum() / stake) if stake else None,
        "Equal-stake return": float(settled.unit_return.mean()) if stake else None,
        "Largest event stake share": float(groups.max() / stake) if stake else None,
    }


def daily_trends(rows, start, end):
    """Return UTC activity and cumulative outcome points within one selected window."""
    observed = _window(rows, "observation_day", start, end)
    activity = (
        observed.assign(captured=1, pending=observed.result.eq("pending"))
        .groupby("observation_day", as_index=False)[["captured", "quote_available", "pending"]]
        .sum()
        .rename(columns={"observation_day": "day"})
    )
    if not observed.empty and observed.reviewed.notna().any():
        activity["reviewed"] = (
            observed.groupby("observation_day").reviewed.sum().reindex(activity.day).to_numpy()
        )
    settled = _window(_eligible(rows), "settlement_day", start, end)
    stake = profit = units = 0.0
    wagers = 0
    by_event = defaultdict(float)
    largest = 0.0
    outcomes = []
    for day, group in settled.groupby("settlement_day"):
        stake += group.stake_usd.sum()
        profit += group.profit_usd.sum()
        units += group.unit_return.sum()
        wagers += len(group)
        for key, amount in group.groupby(["event_namespace", "event_id"]).stake_usd.sum().items():
            by_event[key] += amount
            largest = max(largest, by_event[key])
        outcomes.append(
            {
                "day": day,
                "cumulative_profit_usd": profit,
                "weighted_roi": profit / stake,
                "equal_stake_return": units / wagers,
                "settled_wagers": wagers,
                "event_groups": len(by_event),
                "largest_event_stake_share": largest / stake,
            }
        )
    return activity, pd.DataFrame(outcomes)
