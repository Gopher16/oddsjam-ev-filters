"""Stakeholder research viewer; published artifacts remain read-only."""

import os
from pathlib import Path

import streamlit as st

from oddsjam_ev.dashboard.artifacts import (
    catalogue_labels,
    load_published_run,
    operational_attempts,
    read_dashboard_config,
)
from oddsjam_ev.dashboard.decision_artifacts import load_visual_workspace, load_workspace
from oddsjam_ev.dashboard.evidence import (
    load_decision_sheets,
    load_evidence,
    load_paper_definitions,
)
from oddsjam_ev.dashboard.explanation_artifacts import load_explanations
from oddsjam_ev.dashboard.labels import PRODUCTS, report_dates
from oddsjam_ev.dashboard.pages import (
    broad_discovery,
    decision_workspace,
    research_briefs,
    research_queue,
    suggestion_history,
    task_shell,
)
from oddsjam_ev.dashboard.pages.decision_workspace import sidebar as workspace_sidebar
from oddsjam_ev.dashboard.pages.workspace import PAGES, sidebar_signal_filters
from oddsjam_ev.dashboard.queries import MODE_LABELS, MODES, validate_display_contract


@st.cache_resource(max_entries=1, show_spinner=False)
def _workspace_report(root, run_id):
    """Share one read-only decoded report across connections to the local workspace."""
    run = load_published_run(root, run_id, omit_unused_tables=True)
    validate_display_contract(run.tables)
    return run


def main():
    st.set_page_config(page_title="Betting research", page_icon="◈", layout="wide")
    st.markdown(
        """<style>
    .block-container {padding-top:2rem; max-width:1440px;}
    [data-testid="stMetricValue"] {font-size:1.8rem;}
    [data-testid="stMetricLabel"] {color:#B8C7D9;}
    [data-testid="stSidebar"] {border-right:1px solid #263448;}
    [data-testid="stVerticalBlockBorderWrapper"] {border-radius:14px;}
    h1 {letter-spacing:-0.04em;} h2 {letter-spacing:-0.025em;}
    .stMain {background:radial-gradient(ellipse at top right,#142b38 0%,#0e1621 60%);}
    </style>""",
        unsafe_allow_html=True,
    )
    try:
        cfg = read_dashboard_config(
            Path(os.environ.get("ODDSJAM_DASHBOARD_CONFIG", "configs/dashboard.yaml"))
        )
        root = Path(cfg.artifact_root).resolve()
        labels = catalogue_labels(root, cfg.display_timezone)
    except Exception:
        st.title("Betting research")
        st.session_state.pop("published_run", None)
        st.error(
            "The local report catalogue is unavailable. Check the dashboard configuration; no older report has been substituted."
        )
        return
    st.session_state.task_shell_enabled = cfg.workspace_shell
    st.session_state.study_stages = cfg.study_stages
    st.session_state.study_review = cfg.study_review
    st.session_state.study_decision_journal = cfg.suggestion_journal_root
    st.session_state.interactive_diagnostics = cfg.interactive_diagnostics
    st.session_state.calendar_exploration = cfg.calendar_exploration
    st.session_state.dashboard_display_timezone = cfg.display_timezone
    if cfg.workspace_shell:
        task_shell.style()
        st.title("Research workspace")
    else:
        st.title("Betting research")
        st.caption("Find the next paper study. Review production concerns. Follow the evidence.")
    if "selected_run" not in st.session_state:
        st.session_state.selected_run = next(iter(labels), None)
    if cfg.refresh_pipeline_config:
        from oddsjam_ev.dashboard.refresh_view import render

        render(cfg.refresh_pipeline_config, root)
        labels = catalogue_labels(root, cfg.display_timezone)
    st.sidebar.header("Choose your report")
    st.sidebar.caption("Verified publications · generation time is not data freshness.")
    selected = st.sidebar.selectbox(
        "Research report",
        list(labels),
        index=None,
        placeholder="No published reports",
        format_func=lambda i: labels.get(i, i),
        key="selected_run",
    )
    if st.session_state.get("last_selection") != selected:
        if cfg.workspace_shell and "last_selection" in st.session_state:
            task_shell.clear_report_selection()
        st.session_state.pop("published_run", None)
        for key in list(st.session_state):
            if key.startswith(("filter_", "evidence_term_", "explanation_")) or key in {
                "mode",
                "page",
            }:
                del st.session_state[key]
        st.session_state.last_selection = selected
    if selected is not None:
        st.sidebar.caption("Replays do not make source data newer.")
    if selected is not None and "published_run" not in st.session_state:
        st.session_state.pop("published_run", None)
        try:
            with st.spinner("Checking report integrity…"):
                if cfg.workspace_shell:
                    run = _workspace_report(root, selected)
                else:
                    run = load_published_run(root, selected)
                    validate_display_contract(run.tables)
                st.session_state.published_run = run
        except Exception:
            st.error(
                "This report could not be verified. Review its source files and integrity before reloading. No fallback was loaded."
            )
            return
    run = st.session_state.get("published_run")
    if run is None:
        st.info(
            "No published results were found. Publish research separately; no data has been substituted."
        )
        return
    try:
        if run.root != root or run.result["run_id"] != selected:
            raise ValueError("Selection mismatch")
        run.verify()
    except Exception:
        st.session_state.pop("published_run", None)
        if cfg.workspace_shell:
            _workspace_report.clear(root, selected)
        st.error(
            "The published files changed or are no longer verifiable. Cached results were cleared. Review the files, then explicitly reopen the report."
        )
        return
    st.session_state.pop("verified_evidence", None)
    try:
        st.session_state.verified_evidence = load_evidence(run, cfg)
    except Exception:
        st.error(
            "Linked within-filter evidence could not be verified. It has been cleared; descriptive results remain separate. No fallback evidence was loaded."
        )
    st.session_state.pop("paper_definition_snapshot", None)
    try:
        st.session_state.paper_definition_snapshot = load_paper_definitions(
            run, cfg, st.session_state.get("verified_evidence")
        )
    except Exception:
        st.error(
            "The paper definition snapshot could not be verified. Definition results were cleared; no live register or fallback was loaded."
        )
    st.session_state.pop("prospective_report_snapshot", None)
    try:
        from oddsjam_ev.dashboard.prospective_artifacts import load_prospective_report

        st.session_state.prospective_report_snapshot = load_prospective_report(
            cfg, st.session_state.get("paper_definition_snapshot")
        )
    except Exception:
        st.error(
            "Prospective report could not be verified. Results were cleared; no live register was read."
        )
    st.session_state.pop("lifecycle_report_snapshot", None)
    try:
        from oddsjam_ev.dashboard.lifecycle_artifacts import load_lifecycle_attachment

        st.session_state.lifecycle_report_snapshot = load_lifecycle_attachment(
            cfg, st.session_state.get("paper_definition_snapshot")
        )
    except Exception:
        st.error(
            "Lifecycle report could not be verified. Reviewed changes and monitoring were cleared; no live journal was read."
        )
    st.session_state.pop("decision_sheet_snapshot", None)
    try:
        st.session_state.decision_sheet_snapshot = load_decision_sheets(
            run, cfg, st.session_state.get("verified_evidence")
        )
    except Exception:
        st.error(
            "Configuration sheets could not be verified. They were cleared; no baseline or lifecycle evidence was substituted."
        )
    st.session_state.pop("visual_workspace", None)
    try:
        st.session_state.visual_workspace = load_visual_workspace(run)
    except Exception:
        st.error(
            "Visual diagnostics could not be verified. No other report's charts were substituted."
        )
    old_workspace = st.session_state.pop("decision_workspace", None)
    try:
        st.session_state.decision_workspace = load_workspace(
            run,
            cfg,
            st.session_state.get("verified_evidence"),
            st.session_state.get("decision_sheet_snapshot"),
            old_workspace,
        )
    except Exception:
        st.error(
            "Decision workspace could not be verified. Cached queues/charts were cleared; no other publication or descriptive shortlist was substituted."
        )
    old_explanations = st.session_state.pop("explanation_bundle", None)
    try:
        st.session_state.explanation_bundle = load_explanations(
            run, cfg, st.session_state.get("decision_workspace"), old_explanations
        )
    except Exception:
        st.error(
            "Explanatory publications could not be verified. Cached model views were cleared; no fallback model or training was used."
        )
    pages = dict(PAGES)
    if cfg.research_briefs_root is not None:
        pages[research_briefs.PAGE] = lambda run, _mode, _limit: research_briefs.render(
            run, Path(cfg.research_briefs_root), demo=cfg.research_briefs_demo
        )
    run_id = run.result["run_id"]
    if attachment := cfg.broad_discovery_publications.get(run_id):
        pages[broad_discovery.PAGE] = lambda run, _mode, _limit: broad_discovery.render(
            run, Path(cfg.evidence_root), attachment
        )
    if queue_attachment := cfg.research_queue_publications.get(run_id):
        pages["Opportunities"] = lambda run, mode, limit: decision_workspace.opportunities(
            run, mode, limit, research_queue_attached=True
        )
        pages[research_queue.PAGE] = lambda run, _mode, _limit: research_queue.render(
            run, Path(cfg.evidence_root), queue_attachment, attachment
        )
    if cfg.suggestion_journal_root is not None:
        pages[suggestion_history.PAGE] = lambda run, _mode, _limit: suggestion_history.render(
            run,
            Path(cfg.suggestion_journal_root),
            Path(cfg.suggestion_experiment_root) if cfg.suggestion_experiment_root else None,
        )
    if cfg.workspace_shell:
        page = task_shell.navigation(pages)
    else:
        dates = report_dates(run, cfg.display_timezone)
        with st.expander("Source snapshot & scope"):
            a, b, c = st.columns(3)
            a.caption("ANALYSIS CUTOFF")
            a.write(dates["Analysis cutoff"])
            b.caption("DATA LAST RECEIVED")
            b.write(dates["Data last received"])
            c.caption("EXPORT DATE")
            c.write(dates["Export date"])
        if st.session_state.get("page") not in [None, *pages]:
            st.session_state.pop("page", None)
        page = st.sidebar.selectbox("Explore", list(pages), key="page")
    st.sidebar.divider()
    mode = st.sidebar.selectbox(
        "Funding",
        ["all", *MODES],
        format_func=lambda v: "All funding groups" if v == "all" else MODE_LABELS[v],
        key="mode",
    )
    products = sorted(run.tables["canonical"]["economic_summary"]["product"].unique())
    st.sidebar.selectbox(
        "Product",
        ["all", *products],
        format_func=lambda p: "All products" if p == "all" else PRODUCTS.get(p, p),
        key="filter_product",
    )
    if not cfg.workspace_shell:
        st.sidebar.caption(
            "All-data browsing keeps each signal’s funding and product label. Paper returns remain hypothetical; no blended ROI is calculated."
        )
    st.sidebar.number_input(
        "Minimum analyzed wagers",
        min_value=1,
        max_value=1000000,
        value=cfg.min_analyzed_wagers,
        step=25,
        key="filter_min_wagers",
        help="Display threshold for signal and saved-filter cohorts, not a statistical validation gate.",
    )
    controls = st.sidebar.expander("Refine scope") if cfg.workspace_shell else None
    saved_controls = st.sidebar if cfg.calendar_exploration and page == "Explore history" else None
    if st.session_state.get("decision_workspace") is not None:
        workspace_sidebar(
            st.session_state.decision_workspace,
            run,
            controls=controls,
            saved_controls=saved_controls,
        )
    else:
        sidebar_signal_filters(
            run,
            mode,
            st.session_state.get("filter_product", "all"),
            controls=controls,
            saved_controls=saved_controls,
        )
    st.sidebar.caption(
        "Read-only historical research. No filters, tests or trades are changed here."
    )
    try:
        st.session_state.table_ordinal = 0
        if cfg.workspace_shell:
            task_shell.source_scope(run, cfg.display_timezone, mode, labels[selected])
        if page == task_shell.START:
            task_shell.start()
        else:
            if page == "Opportunities":
                for route in (
                    research_queue.PAGE,
                    research_briefs.PAGE,
                    suggestion_history.PAGE,
                    broad_discovery.PAGE,
                ):
                    if route in pages:
                        st.button(route, on_click=task_shell.navigate, args=(route,))
            pages[page](run, mode, min(cfg.max_display_rows, 20))
        if page == "Evidence & methodology":
            with st.expander("Technical details · local processing attempts"):
                st.caption(
                    "Local operational observations, not research results. A failed attempt never loads an older report automatically."
                )
                attempts = operational_attempts(root)
                if attempts:
                    st.table(attempts[: cfg.max_display_rows], hide_index=True)
    except Exception:
        st.session_state.pop("published_run", None)
        st.error(
            "This published view is unavailable or unsupported. Cached results were cleared; no fallback was loaded."
        )


if __name__ == "__main__":
    main()
