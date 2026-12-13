"""Optional questionnaire for reviewing and saving private research intent."""

import json
from pathlib import Path

import streamlit as st

from oddsjam_ev.analysis.research_briefs import (
    DIMENSIONS,
    GOALS,
    MEASURES,
    PRODUCTS,
    STRENGTHS,
    brief_changes,
    check_venue_products,
    initial_intent,
    validate_brief,
    validate_source,
)
from oddsjam_ev.io.research_briefs import brief_catalogue, load_brief, save_brief
from oddsjam_ev.io.source_csv import fingerprint

PAGE = "Refine my research"
CHOICE = "research_brief_choice"
PREVIEW = "research_brief_preview"
GOAL_LABELS = {
    "discover": "Discover a new TEST filter",
    "evaluate": "Evaluate an existing filter",
    "modify": "Compare an existing rule with a proposed change",
}
PRODUCT_LABELS = {"fixed_odds": "Sportsbooks", "exchange": "Exchanges"}
RANGE_LABELS = {
    "ev": "Advertised EV",
    "odds": "Odds",
    "horizon": "Time before event",
    "liquidity": "Liquidity",
    "width": "Market width",
}
STRENGTH_LABELS = {
    "unrestricted": "No restriction",
    "hard": "Hard constraint",
    "soft": "Soft preference",
    "unknown": "Unknown",
}
UNIT_LABELS = {
    "percent": "Percent",
    "american": "American odds",
    "decimal": "Decimal odds",
    "hours_before_start": "Hours before event start",
    "single_price_usd": "Single-price size (USD)",
    "blended_usd": "Size included in blended odds (USD)",
    "same_side_usd": "Other same-side depth (USD)",
    "opposite_side_usd": "Opposite-side depth (USD)",
    "probability_points": "Probability points",
    "american_points": "American odds points",
    "venue_ticks": "Venue ticks",
}


def _select(container, label, options, value, labels=None):
    return container.selectbox(
        label,
        options,
        index=options.index(value),
        format_func=labels.__getitem__ if labels else str,
    )


def _items(label, values, **kwargs):
    return [
        cell.strip()
        for cell in st.text_input(label, ", ".join(values), max_chars=1000, **kwargs).split(",")
        if cell.strip()
    ]


def _range_controls(ranges):
    result = {}
    st.caption("Limits include their endpoints. Use Hard or Soft when entering a limit.")
    for key, units in MEASURES.items():
        label = RANGE_LABELS[key]
        row = st.columns([2, 2, 1, 1])
        current = ranges[key]
        result[key] = {
            "strength": _select(
                row[0], label + " intent", STRENGTHS, current["strength"], STRENGTH_LABELS
            ),
            "unit": _select(row[1], label + " unit", units, current["unit"], UNIT_LABELS),
            "min": row[2].text_input(label + " min", current["min"], max_chars=40),
            "max": row[3].text_input(label + " max", current["max"], max_chars=40),
        }
    return result


def _form(default, filters, goal, key, *, demo):
    with st.form(key):
        intent = {"goal": goal}
        intent["name"] = st.text_input("Brief name", default["name"], max_chars=140)
        if goal != "discover":
            options = ("", *filters)
            current = default["filter_id"] if default["filter_id"] in filters else ""
            intent["filter_id"] = _select(
                st,
                "Existing saved filter",
                options,
                current,
                {"": "Choose a filter", **filters},
            )
            intent["baseline"] = st.text_input(
                "Prospective baseline reference",
                default["baseline"],
                max_chars=500,
                help="Leave blank if the baseline is unknown.",
            )
        else:
            intent.update(filter_id="", baseline="")
        intent["products"] = st.multiselect(
            "Products",
            PRODUCTS,
            default=default["products"],
            format_func=PRODUCT_LABELS.__getitem__,
        )
        intent["venues"] = _items(
            "Venues of interest",
            default["venues"],
            placeholder="Example: DraftKings, FanDuel",
        )
        st.caption(
            "Optional. Enter sportsbook or exchange names as they appear in your report. "
            "Separate multiple names with commas. Leave blank to keep venue scope broad."
        )
        if demo:
            st.caption("In the synthetic demo report, Book and Other are fictional venue names.")
        intent["access"] = _select(
            st,
            "Access to named venues",
            ("unknown", "reported_access", "unavailable"),
            default["access"],
            {
                "unknown": "Unknown",
                "reported_access": "I have access (self-reported)",
                "unavailable": "Unavailable",
            },
        )
        st.caption("Record your access to the venues you entered above. Choose Unknown if unsure.")
        intent["notes"] = st.text_area("Research notes", default["notes"], max_chars=4000)
        with st.expander("Advanced scope and preferences"):
            st.caption("Blank sport, league, and market fields keep the scope broad.")
            for dimension in DIMENSIONS:
                intent[dimension] = {
                    action: _items(f"{action.title()} {dimension}", default[dimension][action])
                    for action in ("include", "exclude")
                }
            intent["ranges"] = _range_controls(default["ranges"])
            intent["timing"] = _select(
                st,
                "Timing preference",
                ("any", "pre_match", "live", "unknown"),
                default["timing"],
                {"any": "Any", "pre_match": "Pre-match", "live": "Live", "unknown": "Unknown"},
            )
            intent["breadth"] = _select(
                st,
                "Research breadth",
                ("broad", "balanced", "specialized"),
                default["breadth"],
                {value: value.title() for value in ("broad", "balanced", "specialized")},
            )
            intent["max_tests"] = st.number_input(
                "Maximum active tests", 0, 100, default["max_tests"]
            )
            intent["review_minutes"] = st.number_input(
                "Review minutes per week", 0, 10080, default["review_minutes"]
            )
            st.caption("Zero means no workload preference supplied.")
            intent["overlap"] = st.text_area(
                "Overlap tolerance and studies to avoid", default["overlap"], max_chars=4000
            )
            a, b = st.columns(2)
            intent["evaluation_start"] = a.text_input(
                "Evaluation start (YYYY-MM-DD)", default["evaluation_start"], max_chars=10
            )
            intent["evaluation_end"] = b.text_input(
                "Evaluation end (YYYY-MM-DD)", default["evaluation_end"], max_chars=10
            )
            intent["context"] = st.text_area(
                "Funding, sizing, fees and evidence preferences", default["context"], max_chars=4000
            )
            intent["interpretation"] = st.text_area(
                "Proposed interpretation of your notes",
                default["interpretation"],
                max_chars=4000,
            )
        return intent if st.form_submit_button("Review brief") else None


def _intent_summary(intent, filters):
    st.write(f"**Goal** · {GOAL_LABELS[intent['goal']]}")
    if intent["filter_id"]:
        st.text(f"Existing filter · {filters.get(intent['filter_id'], intent['filter_id'])}")
        st.text(f"Prospective baseline · {intent['baseline'] or 'Unknown'}")
    st.write("**Products** · " + ", ".join(PRODUCT_LABELS[p] for p in intent["products"]))
    st.text("Venues · " + (", ".join(intent["venues"]) or "Broad scope"))
    access = {
        "unknown": "Unknown",
        "reported_access": "Owner reports access",
        "unavailable": "Unavailable",
    }
    st.text(f"Venue access · {access[intent['access']]}")
    for key in DIMENSIONS:
        includes = intent[key]["include"]
        excludes = intent[key]["exclude"]
        text = ", ".join(includes) if includes else "All supported values"
        if excludes:
            text += " | Exclude " + ", ".join(excludes)
        st.text(f"{key.title()} · {text}")
    for key, spec in intent["ranges"].items():
        strength = spec["strength"]
        if strength != "unrestricted":
            if strength == "unknown":
                st.text(f"{RANGE_LABELS[key]} · Unknown")
            else:
                low, high = spec["min"] or "Unbounded", spec["max"] or "Unbounded"
                st.text(
                    f"{RANGE_LABELS[key]} · {STRENGTH_LABELS[strength]} · {low} to {high} · {UNIT_LABELS[spec['unit']]}"
                )
    if intent["notes"] or intent["interpretation"]:
        st.markdown("**Notes and proposed interpretation**")
        if intent["notes"]:
            st.text(intent["notes"])
        st.text(intent["interpretation"] or "Open research question. No rule proposed.")


def _diff(previous, intent, source):
    if previous is None:
        return
    changes = brief_changes(previous["intent"], intent)
    if previous["source"] != source:
        changes["source lineage"] = (previous["source"], source)
    if not changes:
        st.caption("This revision has the same answers and source lineage.")
        return
    st.table(
        [
            {
                "Field": key.replace("_", " ").title(),
                "Previous": json.dumps(before, ensure_ascii=False, sort_keys=True),
                "Current": json.dumps(after, ensure_ascii=False, sort_keys=True),
            }
            for key, (before, after) in sorted(changes.items())
        ],
        hide_index=True,
    )


def _source(run, canonical):
    spec = run.result["specification"]
    return validate_source(
        {
            "run_id": run.result["run_id"],
            "snapshot_id": spec["snapshot_id"],
            "canonical_id": canonical["bundle_id"],
            "filter_registry_id": fingerprint(canonical["specification"]["filter_registry"]),
            "as_of": spec["as_of"],
        }
    )


def render(run, root: Path, *, demo=False):
    st.header(PAGE)
    st.caption(
        "Save a private research brief tied to this report. The shortlist keeps its published scope, "
        "and a separate research build is required to evaluate new rules."
    )
    canonical = run.manifests["canonical"]
    filters = {f["id"]: f["name"] for f in canonical["specification"]["filter_registry"]["filters"]}
    classified = canonical["specification"]["economic_policy"]["products"]
    source = _source(run, canonical)
    try:
        choices = {
            v["brief_id"]: v["intent"]["name"] + " · " + v["brief_id"][:8]
            for v in brief_catalogue(root)
        }
        if opened := st.session_state.pop("research_brief_open_next", None):
            if opened in choices:
                st.session_state[CHOICE] = opened
                st.success("Research brief saved.")
        selected = st.selectbox(
            "Research brief",
            ("", *choices),
            key=CHOICE,
            format_func=lambda value: choices.get(value, "New research brief"),
        )
        versions = load_brief(root, selected) if selected else []
    except (OSError, ValueError, KeyError, TypeError):
        st.error("The private brief store could not be verified.")
        return

    latest = versions[-1] if versions else None
    if latest:
        with st.expander("Revision history"):
            revision = st.selectbox("Revision", list(range(len(versions), 0, -1)))
            current = versions[revision - 1]
            st.text(f"Saved {current['saved_at']} · Version {current['version_id']}")
            st.json(current["source"], expanded=False)
            _intent_summary(current["intent"], filters)
            _diff(
                versions[revision - 2] if revision > 1 else None,
                current["intent"],
                current["source"],
            )

    draft = latest["intent"] if latest else initial_intent()
    pin = (str(root), source["run_id"], latest["version_id"] if latest else None)
    suffix = fingerprint(pin)[:16]
    goal = st.selectbox(
        "Research goal",
        GOALS,
        index=GOALS.index(draft["goal"]),
        format_func=GOAL_LABELS.__getitem__,
        key=f"research_brief_goal_{suffix}",
    )
    if answers := _form(draft, filters, goal, f"research_brief_form_{suffix}", demo=demo):
        st.session_state.pop(PREVIEW, None)
        try:
            intent = validate_brief(answers)
            unknown = check_venue_products(intent, classified)
            st.session_state[PREVIEW] = (pin, intent, unknown)
        except ValueError as error:
            st.error(str(error))

    preview = st.session_state.get(PREVIEW)
    if not preview or preview[0] != pin or preview[1]["goal"] != goal:
        return
    _, intent, unknown = preview
    st.subheader("Review this brief")
    _intent_summary(intent, filters)
    with st.expander("Questionnaire answers and source"):
        st.json({"answers": intent, "source": source}, expanded=False)
    if unknown:
        st.text("Venue classification unknown · " + ", ".join(unknown))
    st.caption(
        "Venue access is an owner statement. Liquidity, width, and other new limits "
        "remain unevaluated until a separate evidence review and research build."
    )
    _diff(latest, intent, source)
    if st.button("Save reviewed brief", type="primary"):
        try:
            saved = save_brief(
                root,
                intent,
                source,
                brief_id=selected or None,
                previous_version_id=latest["version_id"] if latest else None,
            )
        except (OSError, ValueError, KeyError, TypeError):
            st.error(
                "The brief could not be saved. Reopen the latest revision and review it again."
            )
        else:
            st.session_state.pop(PREVIEW, None)
            st.session_state["research_brief_open_next"] = saved["brief_id"]
            st.rerun()
