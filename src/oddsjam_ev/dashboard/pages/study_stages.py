"""Read-only stages from exact paper definitions and confirmed application evidence."""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from oddsjam_ev.analysis.experiment_config import aware
from oddsjam_ev.analysis.experiments import replay_experiments
from oddsjam_ev.dashboard.labels import DIMENSIONS, PRODUCTS
from oddsjam_ev.io.decision_register import current_definition_handoff, read_review_journal

STAGES = {
    "REGISTERED": "Approved · awaiting launch",
    "RUNNING": "Active",
    "PAUSED": "Paused",
    "AWAITING_OUTCOMES": "Awaiting outcomes",
    "READY_FOR_REVIEW": "Review due",
    "CLOSED": "Closed",
    "CANCELLED": "Closed · cancelled",
}


def paper_stage(definition, study, overdue, approved):
    """Use recorded status only; a calendar date can flag a review after launch."""
    if study:
        status = study["status"]
        if overdue and status in {"RUNNING", "AWAITING_OUTCOMES"}:
            return "Review due"
        return STAGES[status]
    if approved:
        return STAGES["REGISTERED"]
    if definition["protocol"].get("configuration_reference"):
        return "Ready for review"
    return "Draft"


def _approved(definition, publication_id, events):
    protocol = {
        "contract_version": 2,
        "definition": definition,
        "definition_publication_id": publication_id,
    }
    try:
        handoff = current_definition_handoff(events, protocol)
    except ValueError:
        return False
    if handoff is None:
        return False
    latest = {
        (event["recommendation_bundle_id"], event["proposal_id"]): event
        for event in events
        if event.get("proposal_id")
    }
    return any(
        event.get("suggestion_event_id") == handoff["event_id"]
        and event.get("to_status") == "APPROVED"
        for event in latest.values()
    )


def _version_rows(tables, name, identity):
    table = tables[name]
    return table.loc[table.definition_version_id.eq(identity)]


def paper_cards(events, snapshot, report, limit):
    """Show the latest stage for each exact paper version in the current source scope."""
    tables = report["tables"] if report else {}
    studies = {}
    if report and "prospective_reviews" in tables:
        spec = report["manifest"]["specification"]
        ids = set(tables["prospective_reviews"].experiment_id)
        states = replay_experiments([e for e in spec["events"] if e["experiment_id"] in ids])
        studies = {item["protocol"]["definition"]["version_id"]: item for item in states.values()}
    approvals = []
    if root := st.session_state.get("study_decision_journal"):
        try:
            approvals = read_review_journal(Path(root))
        except (OSError, ValueError, TypeError, KeyError):
            st.warning("The configured proposal journal could not be verified.")
    st.subheader("Paper study stages")

    def card_priority(event):
        identity = event["version_id"]
        study = studies.get(identity)
        operational = study and study["status"] not in {"CLOSED", "CANCELLED"}
        current = snapshot["latest"][event["test_key"]] == identity
        return bool(operational), current, event["recorded_at"]

    for event in sorted(events, key=card_priority, reverse=True)[:limit]:
        identity = event["version_id"]
        protocol = event["protocol"]
        study = studies.get(identity)
        next_review, overdue = None, False
        if study:
            reviews = _version_rows(tables, "prospective_reviews", identity)
            outstanding = reviews.loc[~reviews.review_recorded].sort_values("scheduled_review_utc")
            if (
                len(outstanding)
                and study["launch"]
                and study["status"] not in {"CLOSED", "CANCELLED"}
            ):
                next_review = outstanding.iloc[0].scheduled_review_utc
                overdue = bool(outstanding.iloc[0].review_due)
        approved = _approved(event, snapshot["manifest"]["publication_id"], approvals)
        with st.container(border=True):
            st.markdown(f"#### {protocol['name']} · v{event['version']}")
            st.write(f"**{paper_stage(event, study, overdue, approved)}** · Paper TEST")
            if snapshot["latest"][event["test_key"]] != identity:
                st.caption("Superseded definition · metrics remain scoped to this version.")
            st.write(protocol["hypothesis"])
            scope = [
                f"{DIMENSIONS.get(term['dimension'], term['dimension'])} "
                f"{term['operator']} {term.get('value', term.get('endpoint'))}"
                for term in event["source"]["exact_predicate"]
            ]
            product = event["source"]["product"]
            st.caption(" · ".join([PRODUCTS.get(product, product), *scope]))
            st.write("Baseline · " + protocol["baseline"]["evidence_reference"])
            if study and study["launch"]:
                st.write("Launch (UTC) · " + study["launch"]["payload"]["launched_at_utc"])
            else:
                st.caption("Launch evidence unavailable for this version.")
            if next_review:
                st.write(f"Next review (UTC) · {next_review}" + (" · due" if overdue else ""))
            else:
                st.caption("Next outstanding operational review unavailable.")
            if study:
                _paper_progress(tables, event)
            else:
                st.caption("Enrollment and outcome evidence unavailable.")
    if len(events) > limit:
        st.caption(f"Showing {limit:,} of {len(events):,} paper definitions in scope.")


def _paper_progress(tables, event):
    identity = event["version_id"]
    plan = event["protocol"]
    metrics = _version_rows(tables, "prospective_metrics", identity)
    arms = metrics.loc[metrics.cohort.eq("all_captured_hypothetical")]
    for row in arms.loc[arms.arm.ne("parent")].itertuples():
        st.write(
            f"{row.arm.title()} · {row.settled_wagers}/{plan['min_wagers_per_arm']} settled wagers · "
            f"{row.event_groups}/{plan['min_event_groups_per_arm']} event groups · "
            f"{row.pending} pending"
        )
    reviews = _version_rows(tables, "prospective_reviews", identity)
    if not reviews.empty:
        blockers = json.loads(reviews.iloc[0].blockers_json)
        if blockers:
            st.caption(
                "Open evidence · " + ", ".join(label.replace("_", " ") for label in blockers)
            )
    if "prospective_operator_decisions" not in tables:
        st.caption("This publication predates discretionary decision capture.")
        return
    decisions = _version_rows(tables, "prospective_operator_decisions", identity)
    captured = len(_version_rows(tables, "prospective_observations", identity))
    passed = int(decisions.decision.eq("pass").sum())
    st.write(
        f"Recorded decisions · {len(decisions)} of {captured} enrolled observations · "
        f"Passes {passed} · Paper executions {len(decisions) - passed}"
    )
    st.caption("Total opportunities and unrecorded passes are unknown.")
    if not decisions.empty:
        with st.expander("Recorded paper decisions"):
            columns = {
                "enrollment_id": "Enrollment",
                "decision": "Decision",
                "kelly_stake_usd": "Kelly stake (USD)",
                "checked_capacity_usd": "Checked capacity (USD)",
                "actor": "Reviewer",
                "rationale": "Rationale",
                "recorded_at_utc": "Recorded (UTC)",
            }
            display = decisions[list(columns)].rename(columns=columns).copy()
            for label in ("Kelly stake (USD)", "Checked capacity (USD)"):
                display[label] = display[label].map(
                    lambda amount: "Unknown" if pd.isna(amount) else f"${amount:,.2f}"
                )
            display["Decision"] = display["Decision"].map(
                {"pass": "Pass", "paper_execute": "Paper execute"}
            )
            st.table(display, hide_index=True)


def confirmed_filter_cards(limit):
    """Display applied periods separately from prospective decisions and paper executions."""
    st.subheader("Confirmed filter configurations")
    report = st.session_state.get("lifecycle_report_snapshot")
    if not report:
        st.info("Attach a verified lifecycle publication to see confirmed filter configurations.")
        return
    periods = report["confirmed_periods"]
    spec = report["manifest"]["specification"]
    st.caption("Lifecycle publication cutoff (UTC) · " + spec["as_of"] + " · All confirmed filters")
    if periods.empty:
        st.info("No external configuration evidence is recorded in this publication.")
        return
    for row in periods.iloc[::-1].head(limit).itertuples():
        application = report["application_events"][row.application_id]["payload"]
        reviews = [
            e
            for e in report["monitoring_reviews"]
            if e["payload"]["application_id"] == row.application_id
        ]
        overdue = row.pilot_expiry_review_due and not any(
            aware(e["recorded_at"]) >= aware(row.pilot_expires_at) for e in reviews
        )
        stage = (
            "Closed"
            if not row.current or row.status == "retired"
            else "Review due"
            if overdue
            else "Active"
        )
        with st.container(border=True):
            st.markdown(f"#### {row.filter_id} · {row.configuration_sha256[:12]}")
            st.write(f"**{stage}** · {row.status} · Operator-confirmed application")
            st.write("Effective from (UTC) · " + row.effective_from)
            st.caption("Application evidence · " + application["evidence_reference"])
            prior = application["previous_application_id"]
            if prior:
                baseline = periods.loc[periods.application_id.eq(prior)].iloc[0]
                st.caption("Previous configuration · " + baseline.configuration_sha256[:12])
            else:
                st.caption("Initial confirmed configuration")
            settings = application["settings"]
            for control, label in (("sportsbooks", "Venues"), ("market_types", "Market scope")):
                value = settings.get(control, {}).get("value")
                if isinstance(value, list) and value:
                    st.caption(f"{label} · " + ", ".join(map(str, value)))
            if row.pilot_expires_at:
                st.write("Pilot expiry (UTC) · " + row.pilot_expires_at)
            metrics = report["monitoring_metrics"]
            scope = metrics.loc[
                metrics.application_id.eq(row.application_id)
                & metrics.availability_cohort.eq("all_captured")
            ]
            for result in scope.itertuples():
                label = (
                    "Reported funded executions"
                    if result.execution_mode == "operator_reported_real_money"
                    else "Paper observations"
                )
                st.write(
                    f"{label} · {result.captured} captured · {result.settled} settled · {result.pending} pending"
                )
            if not len(scope) or not scope.captured.any():
                st.caption("No monitoring observations recorded for this period.")
            if reviews:
                latest = reviews[-1]
                st.caption(
                    "Latest monitoring review · "
                    + latest["payload"]["action"].replace("_", " ").title()
                    + " · "
                    + latest["rationale"]
                )
    if len(periods) > limit:
        st.caption(f"Showing {limit:,} of {len(periods):,} confirmed periods.")
