"""Pin interactive inspection to a single persisted visual cohort."""

import json

from oddsjam_ev.io.source_csv import fingerprint


def cohort_keys(rows):
    return [
        fingerprint(row)
        for row in rows[["scope_id", "view", "category_json", "cohort_fingerprint"]].itertuples(
            index=False, name=None
        )
    ]


def cohort_candidates(visuals, row):
    links = visuals["visual_memberships"]
    ids = links.loc[links.scope_id.eq(row["scope_id"]), "bet_id"]
    if ids.duplicated().any():
        return None
    source = visuals["visual_candidates"]
    part = source.loc[source.bet_id.isin(ids)].copy()
    if len(part) != len(ids) or not part.bet_id.is_unique:
        return None
    for key, value in json.loads(row["category_json"]).items():
        part = part.loc[
            part[key].fillna("<missing>").replace("", "<missing>").astype(str).eq(value)
        ]
    if (
        len(part) != row["candidate_count"]
        or fingerprint(sorted(part.bet_id)) != row["cohort_fingerprint"]
        or not part.execution_status.eq(row["execution_status"]).all()
        or not part["product"].eq(row["product"]).all()
    ):
        return None
    eligible = part.diagnostic_eligible
    ev = eligible & part.ev_status.eq("valid")
    joint = ev & part.closing_price_ev_fraction.notna()
    if (eligible.sum(), ev.sum(), joint.sum()) != (
        row["eligible_count"],
        row["ev_matched_count"],
        row["joint_matched_count"],
    ):
        return None
    return part.assign(ev_matched=ev, joint_matched=joint).sort_values("bet_id")
