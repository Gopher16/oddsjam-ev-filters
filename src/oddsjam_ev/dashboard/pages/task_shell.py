"""Opt-in task navigation over the existing verified dashboard views."""

import streamlit as st

from oddsjam_ev.dashboard.labels import PRODUCTS, report_dates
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
        .st-key-task-navigation [data-testid="stHorizontalBlock"] {flex-wrap:wrap;}
        .st-key-task-navigation [data-testid="stColumn"] {min-width:10rem;}
        .st-key-source-scope {line-height:1.5;}
        </style>""",
        unsafe_allow_html=True,
    )


def _navigate(page):
    st.session_state.page = page


def navigation(pages):
    """Keep the task links in the same order across all views."""
    page = st.session_state.get("page", START)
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
                on_click=_navigate,
                args=(route,),
            )
        with st.popover("More research views"):
            for route in pages:
                if route not in TASKS:
                    st.button(route, key=f"task-{route}", on_click=_navigate, args=(route,))
    return page


def source_scope(run, timezone, mode, report_label):
    """Keep report and population visible and put provenance one action away."""
    dates = report_dates(run, timezone)
    product = st.session_state.get("filter_product", "all")
    funding_label = "All funding groups" if mode == "all" else MODE_LABELS[mode]
    product_label = "All products" if product == "all" else PRODUCTS.get(product, product)
    with st.container(border=True, key="source-scope"):
        st.markdown("**Source scope**")
        st.write(f"{funding_label} · {product_label}")
        st.write(f"Analysis cutoff · {dates['Analysis cutoff']}")
        with st.expander("Source details"):
            st.write(report_label)
            st.write(f"Data last received · {dates['Data last received']}")
            st.write(f"Export date · {dates['Export date']}")
            st.text(f"Report ID: {run.result['run_id']}")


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
