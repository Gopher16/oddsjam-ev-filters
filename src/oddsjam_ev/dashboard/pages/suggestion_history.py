"""Read-only review and study lineage from the existing local journals."""

import json
from collections import defaultdict

import streamlit as st

from oddsjam_ev.analysis.experiments import replay_experiments
from oddsjam_ev.analysis.suggestion_history import suggestion_diff
from oddsjam_ev.dashboard.labels import PRODUCTS
from oddsjam_ev.dashboard.queries import MODE_LABELS
from oddsjam_ev.io.decision_register import read_review_journal
from oddsjam_ev.io.experiment_register import read_experiment_events
from oddsjam_ev.io.research_suggestions import suggestion_events

PAGE = "Suggestion history"
ACTIONS = {
    "SAVE": "Recorded revision",
    "REJECT": "Rejected",
    "DEFER": "Deferred",
    "NO_CHANGE": "No change",
    "MODIFY": "Modification requested",
    "LINK": "Linked to a paper definition",
}
FIELDS = {
    "report": "Source report",
    "brief": "Research brief",
    "broad_publication": "Broad hypotheses publication",
    "queue_publication": "Research queue publication",
    "rule": "Rule and scope",
    "review": "Evidence, ranking and limits",
    "guidance": "Scanner and manual guidance",
    "overlap": "Overlap with other proposals",
    "parent_membership": "Comparison cohort",
    "rule_membership": "Wagers matching the rule",
    "family": "Statistical family",
}


def _follow_through(events, version_events, studies):
    linked = next((row for row in version_events if row["action"] == "LINK"), None)
    if linked is None:
        st.caption("This revision has no paper definition link.")
        return
    payload = linked["payload"]
    version = payload["definition_version_id"]
    st.write("Paper definition · " + payload["test_key"])
    st.caption("Definition version " + version[:12])
    approval = [
        e
        for e in events
        if e.get("suggestion_event_id") == linked["event_id"] and e.get("to_status") == "APPROVED"
    ]
    proposals = {(e["recommendation_bundle_id"], e["proposal_id"]) for e in approval}
    decisions = [
        e for e in events if (e.get("recommendation_bundle_id"), e.get("proposal_id")) in proposals
    ]
    if decisions:
        st.table(
            [
                {
                    "Proposal decision": e["to_status"].replace("_", " ").title(),
                    "Reviewer": e["reviewer"],
                    "Rationale": e["rationale"],
                }
                for e in decisions
            ]
        )
    else:
        st.caption("No proposal approval is recorded for this handoff.")
    with st.expander("Pinned baseline and configuration"):
        st.text("Baseline evidence  " + payload["baseline"]["evidence_reference"])
        st.json(payload["baseline"]["filter_config"])
        st.text(
            "Configuration publication  " + payload["configuration_reference"]["publication_id"]
        )
    if studies is None:
        st.caption("Study status is available when an experiment journal is configured.")
        return
    matches = [
        (ident, item)
        for ident, item in studies.items()
        if item["protocol"].get("definition", {}).get("version_id") == version
        and item["registration"]["payload"]["approval_event"].get("suggestion_event_id")
        == linked["event_id"]
    ]
    if not matches:
        st.caption("No study registration is recorded for this handoff.")
        return
    st.table(
        [
            {
                "Study": ident,
                "Status": item["status"].replace("_", " ").title(),
                "Launch recorded": "Yes" if item["launch"] else "No",
                "Observations": len(item["enrollments"]),
                "Reviews": len(item["reviews"]),
            }
            for ident, item in matches
        ]
    )


def render(run, root, experiments):
    st.header(PAGE)
    try:
        events = read_review_journal(root)
        studies = replay_experiments(read_experiment_events(experiments)) if experiments else None
    except (OSError, KeyError, TypeError, ValueError):
        st.error("The configured research journals could not be verified.")
        return
    grouped = defaultdict(list)
    for event in suggestion_events(events):
        grouped[event["suggestion_key"]].append(event)
    if not grouped:
        st.info("No suggestion reviews have been recorded in this journal.")
        return
    st.caption("Review why each idea was kept, set aside, or linked to a paper study.")
    key = st.selectbox("Suggestion", sorted(grouped))
    history = grouped[key]
    revisions = [row for row in history if row["action"] == "SAVE"]
    labels = {
        row["suggestion_version_id"]: f"Revision {number} · {row['payload']['rule']['name']}"
        for number, row in enumerate(revisions, start=1)
    }
    active = st.selectbox(
        "Revision", list(reversed(labels)), format_func=labels.get, key="suggestion-version-" + key
    )
    index = next(i for i, row in enumerate(revisions) if row["suggestion_version_id"] == active)
    row = revisions[index]
    evidence = row["payload"]
    report = evidence["report"]["run_id"]
    st.caption(
        f"Source report {report[:8]} · "
        + (
            "Currently selected report"
            if report == run.result["run_id"]
            else "Earlier or different report"
        )
    )
    if index != len(revisions) - 1:
        st.info(
            "An updated revision is available. This view shows the recorded history of this revision."
        )
    if evidence["brief"]:
        st.caption("Pinned research brief version " + evidence["brief"]["version_id"][:12])
    rule = evidence["rule"]
    st.write(f"{MODE_LABELS[rule['execution_status']]} · {PRODUCTS[rule['product']]}")
    if evidence["review"]["selected"]:
        st.write("Selected for prospective review in the pinned queue.")
    elif evidence["review"]["reasons"]:
        st.write("Left out of the pinned queue · " + " · ".join(evidence["review"]["reasons"]))
    version_events = [r for r in history if r["suggestion_version_id"] == active]
    st.table(
        [
            {
                "Decision": ACTIONS[event["action"]],
                "Reviewer": event["reviewer"],
                "Rationale": event["rationale"],
                "Recorded (UTC)": event["recorded_at"],
            }
            for event in version_events
        ]
    )
    if index:
        with st.expander("Changes from the previous revision", expanded=True):
            changes = suggestion_diff(revisions[index - 1]["payload"], evidence)
            st.write("Changed fields · " + ", ".join(FIELDS[field] for field in changes))
            field = st.selectbox("Field to compare", list(changes), format_func=FIELDS.get)
            left, right = st.columns(2)
            left.caption("Previous revision")
            left.json(changes[field]["before"])
            right.caption("Selected revision")
            right.json(changes[field]["after"])
    with st.expander("Pinned rule, evidence and guidance"):
        st.text("Queue publication  " + evidence["queue_publication"]["id"])
        st.text("Broad hypotheses publication  " + evidence["broad_publication"]["id"])
        st.text("Rule  " + rule["candidate_id"])
        st.code(json.dumps(rule["branches"], indent=2), language="json")
        st.table(
            [
                {
                    "Type": item["kind"].capitalize(),
                    "Trigger": item["trigger"],
                    "Response": item["response"],
                    "Evidence reference": item["reference"],
                }
                for item in evidence["guidance"]
            ]
        )
    st.subheader("Study follow-through")
    _follow_through(events, version_events, studies)
