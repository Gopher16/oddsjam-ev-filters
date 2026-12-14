"""Show the selected prospective proposals and the reasons to keep other rules in review."""

import streamlit as st

from oddsjam_ev.dashboard.artifacts import within
from oddsjam_ev.dashboard.labels import PRODUCTS
from oddsjam_ev.dashboard.pages import broad_discovery
from oddsjam_ev.dashboard.queries import MODE_LABELS
from oddsjam_ev.io.research_queue import load_research_queue

PAGE = "Research queue"
EVIDENCE_LABELS = {
    "corrected_historical_comparison": "Corrected historical comparison",
    "support_qualified_exploratory": "Exploratory support",
    "insufficient_or_conflicting": "Insufficient or conflicting evidence",
}
DIRECTION_LABELS = {
    "opportunity": "Positive historical comparison",
    "loss_association": "Historical loss association",
    "unavailable": "Comparison unavailable",
    "sizing_or_estimand_conflict": "Return measures disagree",
    "relative_or_neutral_association": "Relative or neutral comparison",
}
GUIDANCE_KINDS = {
    "scanner": "Proposed scanner scope",
    "manual": "Repeatable manual checks",
    "discretionary": "Discretionary review",
}
GUIDANCE_STATUS = {
    "historical_predicate_proposed_scanner_scope": "Historical predicate · proposed scanner scope",
    "prospective_hypothesis": "Prospective guidance",
    "owner_heuristic": "Owner-supplied heuristic",
}
ACCESS = {
    "unknown": "Unknown",
    "unavailable": "Unavailable",
    "reported_access": "Owner reports access",
}


def _format(value, spec=".2%"):
    return "Unavailable" if value is None else format(value, spec)


def _points(value):
    return "Unavailable" if value is None else f"{100 * value:.2f} pp"


def _show_source(publication_id, candidate_id):
    st.session_state[f"broad-rule-{publication_id}"] = candidate_id
    st.session_state.page = broad_discovery.PAGE


def _guidance(row):
    for kind, heading in GUIDANCE_KINDS.items():
        st.markdown(f"**{heading}**")
        if kind == "scanner":
            for number, branch in enumerate(row["branches"], start=1):
                st.text(f"Branch {number}  {broad_discovery._label(branch)}")
        for card in (card for card in row["guidance"] if card["kind"] == kind):
            st.caption(GUIDANCE_STATUS[card["status"]])
            st.table(
                [
                    {"Field": label, "Guidance": card[key]}
                    for label, key in (
                        ("Trigger", "trigger"),
                        ("Response", "response"),
                        ("Required observations", "observations"),
                        ("If information is missing", "missing"),
                        ("Source", "reference"),
                    )
                ]
            )
    st.caption("Historical effects of the manual and discretionary checks are unmeasured.")


def _rule(row, publication_id, filter_names):
    stat = row["statistics"]
    scope = filter_names.get(row["filter_id"], "Global report population")
    st.caption(f"{MODE_LABELS[row['execution_status']]} · {PRODUCTS[row['product']]} · {scope}")
    st.write(f"{EVIDENCE_LABELS[row['evidence_tier']]} · {DIRECTION_LABELS[row['direction']]}")
    st.caption(
        "Prospective setup requires owner review of scanner support, baseline, sizing, fees and fills."
    )
    if row["reasons"]:
        st.write("Reasons left out of the queue")
        for reason in row["reasons"]:
            st.text(reason)
    else:
        minimum = row["rank"]["minimum_arm_event_groups"]
        bound = _points(row["rank"]["conservative_pointwise_contrast"])
        st.caption(
            f"The rule beat the comparison group on both return measures after accounting "
            f"for all tests. The smaller group had {minimum} recorded event groups."
            + (
                f" The smaller of the two interval lower bounds was {bound}."
                if bound != "Unavailable"
                else ""
            )
        )
    st.table(
        [
            {
                "Return measure": name,
                "Rule": _format(stat[f"subgroup_{key}"]),
                "Rest of parent": _format(stat[f"complement_{key}"]),
                "Estimated return gap range": (
                    f"{_points(stat[measure + '_ci_low'])} to {_points(stat[measure + '_ci_high'])}"
                    if stat[measure + "_ci_low"] is not None
                    else "Unavailable"
                ),
            }
            for name, key, measure in (
                ("Stake-weighted ROI", "weighted_roi", "weighted"),
                ("Equal-stake return", "equal_stake_return", "equal_stake"),
            )
        ]
    )
    st.caption(
        "Rest of parent means comparable recorded wagers that did not match this rule. "
        "The range describes the difference in historical returns, in percentage points."
    )
    minutes = row["review_minutes"]
    estimate = f"{minutes} min/week (declared estimate)" if minutes is not None else "Unestimated"
    st.write(f"{row['recorded_matches']} historical matches · Weekly review time {estimate}")
    if row["venue_coverage"]:
        st.table(
            [
                {
                    "Venue": item["venue"],
                    "Historical coverage": broad_discovery.VENUE_REASONS[item["reason"]],
                    "Access": ACCESS[item["access"]],
                    "Access source": item["access_reference"] or "Unavailable",
                }
                for item in row["venue_coverage"]
            ]
        )
    fit = row["brief_fit"]
    if fit:
        with st.expander("Fit to the pinned research brief"):
            for title, key in (
                ("Aligned", "aligned"),
                ("Conflicts", "conflicts"),
                ("Separate review", "unevaluated"),
            ):
                if fit[key]:
                    st.write(title + " · " + ", ".join(fit[key]))
            if fit["requested_venues"]:
                broad_discovery._venues(fit["requested_venues"])
    with st.expander("Component evidence"):
        st.caption("Component returns are descriptive. Their wagers can overlap.")
        st.table(
            [
                broad_discovery._evidence(f"Branch {number}", item["evidence"])
                for number, item in enumerate(row["components"], start=1)
            ]
        )
    with st.expander("Scanner setup and manual guidance"):
        _guidance(row)
    st.button(
        "Open this rule in Broad hypotheses",
        on_click=_show_source,
        args=(publication_id, row["candidate_id"]),
        key="queue-source-" + row["candidate_id"],
    )


def render(run, root, queue_attachment, broad_attachment):
    st.header(PAGE)
    try:
        result = load_research_queue(
            within(root, root / queue_attachment), run, within(root, root / broad_attachment)
        )
    except (OSError, ValueError, TypeError, KeyError):
        st.error("The research queue could not be verified for this report and broad family.")
        return
    st.write(
        "Use this shortlist to decide which ideas are worth testing on paper. "
        "Open a proposal to see why it made the list and what to check before starting a paper test."
    )
    capacity = result["capacity"]
    selected = result["selected"]
    st.write(
        f"{len(selected)} of {capacity['slots']} review slots filled · {capacity['unfilled']} open"
    )
    st.caption(
        f"{capacity['breadth'].capitalize()} scope preference · "
        f"Overlap limit {_format(capacity['overlap_limit'], '.0%')} · "
        f"{result['hypothesis_count']} tests in the original correction family"
    )
    if selected:
        st.caption(
            f"Declared workload {capacity['known_review_minutes']} min/week across estimated proposals"
            f" · {capacity['unknown_estimates']} unestimated"
            + (f" · {capacity['weekly_limit']} min/week limit" if capacity["weekly_limit"] else "")
        )
    else:
        st.info(
            "No rule qualifies for the queue under this publication's evidence and operating limits."
        )
    rows = {r["candidate_id"]: r for r in result["rows"]}
    if selected:
        st.subheader("Selected for prospective review")
        st.table(
            [
                {
                    "Proposal": row["name"],
                    "Funding": MODE_LABELS[row["execution_status"]],
                    "Product": PRODUCTS[row["product"]],
                    "Venue": ", ".join(item["venue"] for item in row["venue_coverage"]),
                    "Historical matches": row["recorded_matches"],
                    "Review time per week": (
                        f"{row['review_minutes']} min" if row["review_minutes"] else "Unestimated"
                    ),
                }
                for row in (rows[ident] for ident in selected)
            ]
        )
        st.caption(
            "Selection uses historical comparison strength, scope preference and recorded overlap."
        )
    alternatives = [ident for ident in rows if ident not in selected]
    if alternatives:
        with st.expander("Alternatives and missing evidence", expanded=not selected):
            st.table(
                [
                    {
                        "Rule": rows[ident]["name"],
                        "Evidence": EVIDENCE_LABELS[rows[ident]["evidence_tier"]],
                        "Reasons": " · ".join(rows[ident]["reasons"]),
                    }
                    for ident in alternatives
                ]
            )
    ident = st.selectbox(
        "Inspect a proposal",
        [*selected, *alternatives],
        format_func=lambda value: rows[value]["name"],
        key="research-queue-" + result["manifest"]["publication_id"],
    )
    with st.expander("Overlap with other proposals"):
        st.caption(
            "Overlap uses eligible wagers and recorded event proxies from the pinned family."
        )
        st.table(
            [
                {
                    "Other rule": rows[pair["right"] if pair["left"] == ident else pair["left"]][
                        "name"
                    ],
                    "Shared wagers": pair["shared_wagers"],
                    "Shared event groups": pair["shared_events"],
                    "Wager overlap": _format(pair["wager_overlap"], ".1%"),
                    "Event overlap": _format(pair["event_overlap"], ".1%"),
                    "Relationship": pair["relationship"].replace("_", " ").capitalize(),
                }
                for pair in result["overlap"]
                if ident in (pair["left"], pair["right"])
            ]
            or [{"Other rule": "One published proposal"}]
        )
    source = result["manifest"]["specification"]["broad_discovery"]
    filters = run.manifests["canonical"]["specification"]["filter_registry"]["filters"]
    _rule(rows[ident], source["publication_id"], {item["id"]: item["name"] for item in filters})
    with st.expander("Publication details"):
        st.text("Queue publication  " + result["manifest"]["publication_id"])
        st.text("Broad discovery publication  " + source["publication_id"])
        st.text("Original correction family  " + result["correction_family"])
