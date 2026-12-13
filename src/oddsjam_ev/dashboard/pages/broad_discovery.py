"""Read-only inspection of the complete published broad research family."""

import json
from itertools import groupby
from pathlib import Path

import streamlit as st

from oddsjam_ev.dashboard.artifacts import within
from oddsjam_ev.dashboard.labels import PRODUCTS
from oddsjam_ev.dashboard.queries import MODE_LABELS
from oddsjam_ev.io.broad_discovery import load_broad_discovery

PAGE = "Broad hypotheses"
DIMENSIONS = {
    "sportsbook": "Venue",
    "sport": "Sport",
    "league": "League",
    "market_family": "Market family",
    "advertised_ev_percent": "Advertised EV",
}
VENUE_REASONS = {
    "recorded_exact_venue": "Observed in the parent",
    "venue_outside_exact_parent": "Data collection required for this parent",
    "exact_venue_missing_from_source": "Data collection required for this venue",
}
ACCESS = {
    "unknown": "Unknown",
    "reported_access": "Access reported by brief owner",
    "unavailable": "Access unavailable according to brief owner",
}


def _value(value, pattern):
    return "Unavailable" if value is None else format(value, pattern)


def _label(terms):
    return " and ".join(
        f"{DIMENSIONS[dimension]} {operator} {value}"
        f"{'%' if dimension == 'advertised_ev_percent' else ''}"
        for dimension, operator, value in terms
    )


def _evidence(label, row):
    return {
        "Cohort": label,
        "Recorded": row["candidate_count"],
        "Eligible": row["diagnostic_eligible_count"],
        "Event groups": row["event_proxy_count"],
        "Stake (USD)": _value(row["eligible_stake_usd"], ",.2f"),
        "Reported profit (USD)": _value(row["reported_profit_usd"], ",.2f"),
        "Stake-weighted ROI": _value(row["stake_weighted_roi"], ".2%"),
        "Equal-stake return": _value(row["equal_stake_mean_return"], ".2%"),
    }


def _venues(rows):
    st.table(
        [
            {"Venue": item["venue"], "Source evidence": VENUE_REASONS[item["reason"]]}
            for item in rows
        ]
    )


def _fit(fit):
    with st.expander("Fit to the pinned research brief"):
        st.write("Venue access · " + ACCESS[fit["owner_reported_access"]])
        for title, key in (
            ("Matches the rule scope", "aligned"),
            ("Conflicts with the rule scope", "conflicts"),
            ("Requires separate review", "unevaluated"),
        ):
            if fit[key]:
                st.write(title + " · " + ", ".join(fit[key]))
        if fit["requested_venues"]:
            _venues(fit["requested_venues"])


def render(run, evidence_root: Path, attachment: str):
    st.header(PAGE)
    try:
        result = load_broad_discovery(within(evidence_root, evidence_root / attachment), run)
    except (OSError, ValueError, TypeError, KeyError):
        st.error("The broad discovery publication could not be verified for this report.")
        return

    manifest = result["manifest"]
    audit = result["audit"]
    st.caption(
        "This publication uses predeclared rules and exact report populations. "
        "The sidebar controls apply to other research views."
    )
    tests = sorted(result["hypotheses"], key=lambda row: row["signal_candidate_id"])
    grouped = {
        ident: list(rows) for ident, rows in groupby(tests, lambda t: t["signal_candidate_id"])
    }
    positive = sum(
        all(t["exploratory_holm_reject"] for t in rows if t["direction"] == "positive")
        for rows in grouped.values()
    )
    st.write(
        f"{len(result['rules'])} predeclared rules · {len(tests)} directional tests · "
        f"{audit['blocked_hypotheses']} unavailable tests retained in the correction"
    )
    if positive == 0:
        st.info("No rule showed a positive difference on both return measures after correction.")
    else:
        st.info(
            f"{positive} rule(s) showed a positive difference on both measures after correction. "
            "Differences are exploratory and compare each rule with its recorded complement."
        )
    choices = {row["candidate_id"]: row for row in result["rules"]}
    selected = st.selectbox(
        "Inspect a published rule",
        list(choices),
        format_func=lambda ident: choices[ident]["name"],
        key="broad-rule-" + manifest["publication_id"],
    )
    rule = choices[selected]
    parent = next(p for p in result["parents"] if p["parent_id"] == rule["parent_id"])
    registry = run.manifests["canonical"]["specification"]["filter_registry"]["filters"]
    filters = {item["id"]: item["name"] for item in registry}
    scope = filters[rule["filter_id"]] if rule["filter_id"] else "Global report population"
    st.caption(f"{MODE_LABELS[rule['execution_status']]} · {PRODUCTS[rule['product']]} · {scope}")
    if rule["source_status"] == "unobserved_parent":
        st.info("This report has no recorded wagers in the declared parent.")
    st.subheader("Rule and comparison")
    for number, branch in enumerate(rule["branches"], start=1):
        st.text(f"Branch {number}  {_label(branch)}")
    if len(rule["branches"]) > 1:
        st.caption("A wager matching multiple branches appears once in the rule.")
    evidence = [
        ("Parent", parent["evidence"]),
        ("Rule matches", rule["subgroup"]),
        ("Rest of parent", rule["complement"]),
    ]
    st.table([_evidence(label, row) for label, row in evidence])
    with st.expander("Component and sizing evidence"):
        st.caption("Components can share wagers. Their results are descriptive.")
        st.table(
            [
                _evidence(f"Branch {number}", component["evidence"])
                for number, component in enumerate(
                    (row for row in result["components"] if row["candidate_id"] == selected),
                    start=1,
                )
            ]
        )
        sizing_rows = [
            _evidence(f"{label} · {regime['regime']}", regime)
            for label, row in evidence
            for regime in row["sizing_regimes"]
        ]
        if sizing_rows:
            st.table(sizing_rows)

    with st.expander("Recorded field coverage"):
        st.table(
            [
                {
                    "Field": DIMENSIONS[row["field"]],
                    "Available": row["available"],
                    "Recorded in parent": row["total"],
                }
                for row in rule["field_coverage"]
            ]
        )
    if rule["venue_coverage"]:
        st.subheader("Venue coverage")
        _venues(rule["venue_coverage"])
    if rule["brief_fit"] is not None:
        _fit(rule["brief_fit"])

    statistic = next(row for row in result["statistics"] if row["candidate_id"] == selected)
    with st.expander("Exploratory tests and support"):
        st.caption("Holm correction covers every rule, both return measures, and both directions.")
        gates = json.loads(statistic["gate_reasons_json"])
        if gates:
            st.write(
                "Support requirements · " + ", ".join(text.replace("_", " ") for text in gates)
            )
        st.table(
            [
                {
                    "Measure": {
                        "weighted": "Stake-weighted ROI",
                        "equal_stake": "Equal-stake return",
                    }[test["measure"]],
                    "Difference": _value(statistic[test["measure"] + "_difference"], ".2%"),
                    "Direction": test["direction"].capitalize(),
                    "Raw p-value": _value(test["raw_pvalue"], ".4g"),
                    "Holm p-value": _value(test["holm_pvalue"], ".4g"),
                    "Holm rejection": "Unavailable"
                    if test["placeholder_in_correction"]
                    else "Yes"
                    if test["exploratory_holm_reject"]
                    else "No",
                }
                for test in grouped[selected]
            ]
        )
    with st.expander("Publication and work limits"):
        spec = manifest["specification"]
        st.text(f"Publication  {manifest['publication_id']}")
        if spec["brief_version_id"]:
            st.text(f"Brief version  {spec['brief_version_id']}")
        st.table(
            [
                {
                    "Work limit": label,
                    "Used": audit["usage"][key],
                    "Maximum": spec["policy"]["max_" + key],
                }
                for key, label in (
                    ("scan_rows", "Rows scanned"),
                    ("memberships", "Membership links"),
                )
            ]
        )
