"""Select members of an existing visual period or activity bucket."""

import json

import pandas as pd

from oddsjam_ev.io.source_csv import fingerprint


def calendar_keys(rows, activity):
    grain = (
        ["view", "category_json"]
        if activity
        else ["platform", "resolution", "period_start", "period_end_exclusive"]
    )
    return [
        fingerprint([None if pd.isna(value) else value for value in identity])
        for identity in rows[["scope_id", *grain]].itertuples(index=False, name=None)
    ]


def calendar_members(visuals, row, *, activity):
    """Resolve the exact recorded membership without reconstructing economics."""
    links = visuals["visual_memberships"]
    ids = links.loc[links.scope_id.eq(row["scope_id"]), "bet_id"]
    candidates = visuals["visual_candidates"]
    source = candidates.loc[candidates.bet_id.isin(ids)]
    if (
        ids.duplicated().any()
        or len(source) != len(ids)
        or not source.bet_id.is_unique
        or not source.execution_status.eq(row["execution_status"]).all()
        or not source["product"].eq(row["product"]).all()
    ):
        return None
    source = source.loc[source.source_date.notna()]
    if activity:
        for column, value in json.loads(row["category_json"]).items():
            source = source.loc[source[column].eq(value)]
        if (
            len(source) != row["logged_candidate_count"]
            or source.source_date.nunique() != row["active_source_day_denominator"]
        ):
            return None
    else:
        if row["period_status"] != "observed":
            return None
        if pd.notna(row["platform"]):
            platform = source.sportsbook.fillna("<missing>").replace("", "<missing>")
            source = source.loc[platform.eq(row["platform"])]
        source = source.loc[
            source.source_date.ge(row["period_start"][:10])
            & source.source_date.lt(row["period_end_exclusive"][:10])
        ]
        if (
            len(source) != row["candidate_count"]
            or source.diagnostic_eligible.sum() != row["eligible_count"]
        ):
            return None
    return source.sort_values(["source_date", "bet_id"])
