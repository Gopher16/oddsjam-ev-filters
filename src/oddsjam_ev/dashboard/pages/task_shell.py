"""Opt-in task navigation over the existing verified dashboard views."""

import streamlit as st

from oddsjam_ev.dashboard.labels import PRODUCTS, pretty, report_dates
from oddsjam_ev.dashboard.pages.decision_workspace import reset, scope
from oddsjam_ev.dashboard.queries import MODE_LABELS

START = "Start"
TASKS = {
    START: "Start",
    "Opportunities": "Compare hypotheses",
    "Paper-test definitions": "Active studies",
    "Explore history": "Investigate",
}


def style():
    """Give the task shell a consistent rhythm and visible keyboard focus."""
    st.markdown(
        """<style>
        .block-container {max-width:1200px; padding-top:2.25rem;}
        .stMain [data-testid="stHeading"] {scroll-margin-top:4rem;}
        .stApp :focus-visible {outline:3px solid #79D5E5; outline-offset:2px;}
        .st-key-task-navigation button {min-height:44px;}
        .st-key-task-navigation button[data-testid="stBaseButton-primary"] {
            background:#154D82; border-color:#79D5E5; color:white;
        }
        .st-key-task-navigation [data-testid="stHorizontalBlock"] {flex-wrap:wrap;}
        .st-key-task-navigation [data-testid="stColumn"] {min-width:10rem;}
        .st-key-source-scope {line-height:1.5;}
        </style>""",
        unsafe_allow_html=True,
    )


def navigate(page):
    st.session_state.page = page


def clear_report_selection():
    """Discard the previous report's linked candidate and diagnostic controls."""
    reset()
    for key in list(st.session_state):
        if key.startswith("diagnostic_"):
            del st.session_state[key]


def _candidate_route(candidate):
    workspace = st.session_state.get("decision_workspace")
    if workspace:
        for record in workspace["queues"]["records"]:
            if record["candidate_id"] == candidate:
                return {
                    "opportunities": "Opportunities",
                    "production_changes": "Production health",
                }.get(record["queue"], "Overview")
    return "Opportunities"


def navigation(pages):
    """Keep the task links in the same order across all views."""
    candidate = st.query_params.get("candidate")
    page = st.session_state.get("page")
    if page is None:
        page = _candidate_route(candidate) if candidate else START
    if page not in {START, *pages}:
        page = START
    st.session_state.page = page
    with st.container(key="task-navigation"):
        for column, (route, label) in zip(st.columns(len(TASKS)), TASKS.items(), strict=True):
            column.button(
                label,
                key=f"task-{route}",
                type="primary" if route == page else "secondary",
                width="stretch",
                on_click=navigate,
                args=(route,),
            )
        with st.popover("More research views"):
            for route in pages:
                if route not in TASKS:
                    st.button(route, key=f"task-{route}", on_click=navigate, args=(route,))
    return page


def source_scope(run, timezone, mode, report_label):
    """Keep report and population visible and put provenance one action away."""
    dates = report_dates(run, timezone)
    product = st.session_state.get("filter_product", "all")
    funding_label = "All funding groups" if mode == "all" else MODE_LABELS[mode]
    product_label = "All products" if product == "all" else PRODUCTS.get(product, product)
    selection = scope()
    filters = [
        f"{field.replace('_', ' ').capitalize()}: {', '.join(pretty(value, field) for value in values)}"
        for field, values in selection["selections"].items()
        if values
    ]
    if selection["saved"] != "all":
        registry = run.manifests["canonical"]["specification"]["filter_registry"]["filters"]
        saved = next(
            (f["name"] for f in registry if f["id"] == selection["saved"]), selection["saved"]
        )
        filters.insert(0, f"Saved filter: {saved}")
    qualification = (
        ("Evidence tier", "filter_workspace_tiers"),
        ("Setup readiness", "filter_workspace_setup"),
        ("Confirmed lifecycle", "filter_workspace_lifecycle"),
    )
    for label, key in qualification:
        if values := st.session_state.get(key):
            filters.append(f"{label}: {', '.join(value.replace('_', ' ') for value in values)}")
    with st.container(border=True, key="source-scope"):
        st.markdown("**Source scope**")
        st.write(f"Report {run.result['run_id'][:8]} · {funding_label} · {product_label}")
        st.write(f"Analysis cutoff · {dates['Analysis cutoff']}")
        if filters:
            st.caption(" · ".join(filters))
        st.button("Reset selection", on_click=reset, help="Keep this report, funding and product.")
        with st.expander("Source details"):
            st.write(report_label)
            st.write(f"Data last received · {dates['Data last received']}")
            st.write(f"Export date · {dates['Export date']}")
            ingest = run.manifests["canonical"]["specification"]["ingestion_manifest"]
            declared = {
                item["source"].get("scope", "unknown")
                for item in ingest["specification"]["imports"]
            }
            st.write("Declared export coverage · " + ", ".join(sorted(declared)))
            st.text(f"Report ID: {run.result['run_id']}")


def evidence_table(frame, limit):
    """Use a native table for the initial evidence slice in the task shell."""
    st.table(frame.head(limit), hide_index=True, border="horizontal")
    if len(frame) > limit:
        st.caption(f"Showing the first {limit:,} of {len(frame):,} published rows in scope.")


def start():
    """Show which report tasks are supported before opening a detailed view."""
    st.header("Start")
    if st.session_state.get("decision_workspace") is None:
        st.info(
            "Hypotheses unavailable. Open Compare hypotheses for the review-queue requirements."
        )
    if st.session_state.get("paper_definition_snapshot") is None:
        st.info("Study status unavailable. Active studies requires a linked paper-test snapshot.")
    if st.session_state.get("visual_workspace") or st.session_state.get("decision_workspace"):
        st.write("Historical diagnostics available in Investigate.")
    else:
        st.info(
            "Interactive diagnostics unavailable. Investigate includes the published descriptive slices."
        )
