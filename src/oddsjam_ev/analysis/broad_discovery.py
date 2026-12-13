"""Evaluate one predeclared family of compound rules against exact parents."""

from dataclasses import replace

import pandas as pd

from oddsjam_ev.analysis.compound_predicates import (
    CATEGORIES,
    UNAVAILABLE,
    branch_masks,
    normalize_branches,
)
from oddsjam_ev.analysis.continuous_ev import parse_ev
from oddsjam_ev.analysis.multidimensional_config import EV_DIMENSION
from oddsjam_ev.analysis.multidimensional_discovery import (
    DiscoveryBudgetExceeded,
    reconcile_discovery_inputs,
)
from oddsjam_ev.analysis.prioritization_config import PrioritizationConfig
from oddsjam_ev.analysis.research_briefs import initial_intent
from oddsjam_ev.analysis.signal_prioritization import build_prioritization
from oddsjam_ev.analysis.sizing_diagnostics import summarize_sizing_cohort
from oddsjam_ev.io.source_csv import fingerprint

INFERENCE = replace(
    PrioritizationConfig(),
    approval_reference="R17 complete-family exploratory policy approved 2026-12-13",
)


def normalize_policy(raw):
    """Validate the complete rule ledger and its predeclared work limits."""
    if (
        not isinstance(raw, dict)
        or set(raw) != {"contract_version", "max_scan_rows", "max_memberships", "rules"}
        or type(raw["contract_version"]) is not int
        or raw["contract_version"] != 1
    ):
        raise ValueError("Expected an R17 version 1 discovery policy.")
    for key in ("max_scan_rows", "max_memberships"):
        if type(raw[key]) is not int or not 1 <= raw[key] <= 2_000_000:
            raise ValueError(f"{key} must be between 1 and 2,000,000.")
    if not isinstance(raw["rules"], list) or not 1 <= len(raw["rules"]) <= 40:
        raise ValueError("Declare between one and 40 rules.")
    names = set()
    predicates = set()
    rules = []
    for rule in raw["rules"]:
        if not isinstance(rule, dict) or set(rule) != {"name", "parent", "branches"}:
            raise ValueError("Each rule requires a name, parent and structured branches.")
        name, parent = rule["name"], rule["parent"]
        if (
            not isinstance(name, str)
            or not 1 <= len(name) <= 140
            or name != name.strip()
            or name.casefold() in names
        ):
            raise ValueError("Rule names must be unique and at most 140 characters.")
        if (
            not isinstance(parent, dict)
            or set(parent) - {"execution_status", "product", "filter_id"}
            or parent.get("execution_status") not in ("real_money", "paper")
            or parent.get("product") not in ("fixed_odds", "exchange")
        ):
            raise ValueError("Each parent needs one supported funding group and product.")
        filter_id = parent.get("filter_id")
        if "filter_id" in parent and (
            not isinstance(filter_id, str)
            or not 1 <= len(filter_id) <= 140
            or filter_id != filter_id.strip()
            or filter_id.casefold() in UNAVAILABLE
        ):
            raise ValueError("Use an exact canonical saved-filter ID.")
        branches = normalize_branches(rule["branches"])
        parent = {**parent, "filter_id": filter_id}
        signature = fingerprint({"parent": parent, "branches": branches})
        if signature in predicates:
            raise ValueError("Duplicate rule in the same parent.")
        predicates.add(signature)
        names.add(name.casefold())
        rules.append({"name": name, "parent": parent, "branches": branches})
    return {**raw, "rules": sorted(rules, key=lambda rule: rule["name"].casefold())}


def _venue_requests(venues, found, source_venues):
    return [
        {
            "venue": venue,
            "status": "observed_in_parent" if venue in found else "data_collection_required",
            "reason": (
                "recorded_exact_venue"
                if venue in found
                else "venue_outside_exact_parent"
                if venue in source_venues
                else "exact_venue_missing_from_source"
            ),
        }
        for venue in sorted(venues)
    ]


def _brief_fit(brief, scope, branches, parent_venues, source_venues):
    if brief is None:
        return None
    intent = brief["intent"]
    aligned, conflicts, unevaluated = [], [], []
    (aligned if scope["product"] in intent["products"] else conflicts).append("Product")
    (aligned if scope["filter_id"] == (intent["filter_id"] or None) else conflicts).append(
        "Goal and saved-filter parent"
    )
    for dimension, label, include, exclude in (
        ("sportsbook", "Named venues", intent["venues"], []),
        ("sport", "Sports", intent["sports"]["include"], intent["sports"]["exclude"]),
        ("league", "Leagues", intent["leagues"]["include"], intent["leagues"]["exclude"]),
        ("market_family", "Markets", intent["markets"]["include"], intent["markets"]["exclude"]),
    ):
        if not (include or exclude):
            continue
        terms = [next((v for d, _, v in branch if d == dimension), None) for branch in branches]
        known = set(terms) - {None}
        if (include and known - set(include)) or known.intersection(exclude):
            conflicts.append(label + " · a branch declares a value outside the brief")
        elif None in terms:
            unevaluated.append(label + " · at least one branch leaves the field broad")
        else:
            aligned.append(label)
    defaults = initial_intent()
    for key, label in (
        ("ranges", "Numeric constraints"),
        ("timing", "Timing"),
        ("breadth", "Research breadth"),
        ("max_tests", "Active test capacity"),
        ("review_minutes", "Review time"),
        ("overlap", "Overlap preference"),
        ("evaluation_start", "Evaluation start"),
        ("evaluation_end", "Evaluation end"),
        ("baseline", "Baseline description"),
        ("context", "Funding, sizing, fees and evidence preferences"),
        ("notes", "Research notes"),
        ("interpretation", "Proposed interpretation"),
    ):
        if intent[key] != defaults[key]:
            unevaluated.append(label)
    return {
        "aligned": aligned,
        "conflicts": conflicts,
        "unevaluated": unevaluated,
        "owner_reported_access": intent["access"],
        "requested_venues": _venue_requests(intent["venues"], parent_venues, source_venues),
    }


def _field_coverage(parent, branches):
    rows = []
    for dimension in sorted({d for branch in branches for d, _, _ in branch}):
        if dimension == EV_DIMENSION:
            available = parse_ev(parent.percentage).ev_status.eq("valid")
        else:
            values = parent[dimension].astype("string").str.strip().str.casefold()
            available = values.notna() & ~values.isin(UNAVAILABLE)
        rows.append({"field": dimension, "available": int(available.sum()), "total": len(parent)})
    return rows


def build_broad_discovery(canonical, dimensions, diagnostics, policy, sizing, lineage, brief=None):
    """Freeze all memberships before evaluating complete-family returns."""
    data, resolved = reconcile_discovery_inputs(
        canonical, dimensions, diagnostics, sorted(CATEGORIES)
    )
    family = "family:" + fingerprint(lineage)
    usage = {"scan_rows": 0, "memberships": 0}
    members = []

    def spend(key, count):
        usage[key] += count
        if usage[key] > policy["max_" + key]:
            raise DiscoveryBudgetExceeded(
                {"family_id": family, "budget": key, "usage": dict(usage)}
            )

    def record(ident, role, group):
        spend("memberships", len(group))
        members.extend((ident, role, bet) for bet in group.bet_id)

    source_venues = set(data.sportsbook.dropna())
    scopes = data.groupby(["execution_status", "product"], sort=True).indices
    filter_ids = resolved.groupby("filter_id").bet_id.agg(set).to_dict()
    parents, rules, components, comparisons = {}, [], [], []
    for rule in policy["rules"]:
        scope = rule["parent"]
        filter_id = scope["filter_id"]
        parent_id = "parent:" + fingerprint({"family": family, **scope})
        if parent_id not in parents:
            indices = scopes.get((scope["execution_status"], scope["product"]), [])
            parent = data.iloc[indices]
            if filter_id is not None:
                spend("scan_rows", len(parent))
                parent = parent.loc[parent.bet_id.isin(filter_ids.get(filter_id, set()))]
            record(parent_id, "parent", parent)
            parents[parent_id] = (scope, parent, set(parent.sportsbook.dropna()))
        _, parent, _ = parents[parent_id]
        branches = rule["branches"]
        dimensions_used = {d for branch in branches for d, _, _ in branch}
        spend("scan_rows", len(parent) * (1 + len(dimensions_used) + sum(map(len, branches))))
        ident = "rule:" + fingerprint({"parent": parent_id, "branches": branches})
        combined = pd.Series(False, index=parent.index)
        for branch, matches in zip(branches, branch_masks(parent, branches), strict=True):
            component_id = "component:" + fingerprint({"rule": ident, "terms": branch})
            component = parent.loc[matches]
            record(component_id, "component", component)
            components.append((ident, component_id, branch, component))
            combined |= matches
        subgroup, complement = parent.loc[combined], parent.loc[~combined]
        record(ident, "subgroup", subgroup)
        rules.append(
            (
                {
                    "candidate_id": ident,
                    "family_id": family,
                    "parent_id": parent_id,
                    "name": rule["name"],
                    **scope,
                },
                branches,
                subgroup,
                complement,
            )
        )
        comparisons.append(
            {
                "candidate_id": ident,
                "parent_count": len(parent),
                "subgroup_count": len(subgroup),
                "complement_count": len(complement),
            }
        )

    membership = pd.DataFrame(members, columns=["scope_id", "role", "bet_id"])
    tables, inference_audit = build_prioritization(
        {
            "signal_candidates": pd.DataFrame([row for row, *_ in rules]),
            "signal_membership": membership,
            "signal_comparisons": pd.DataFrame(comparisons),
        },
        diagnostics,
        INFERENCE,
        unobserved_parents=frozenset(
            ident for ident, (_, group, _) in parents.items() if group.empty
        ),
    )

    def describe(group):
        # Keep descriptive economics available even when inference support is insufficient.
        summary = summarize_sizing_cohort(group, sizing)
        return {
            **summary,
            "sizing_regimes": [
                {"regime": str(regime), **summarize_sizing_cohort(part, sizing)}
                for regime, part in group.groupby("sizing_regime", sort=True, dropna=False)
            ],
        }

    rule_rows = []
    for row, branches, subgroup, complement in rules:
        scope, parent, parent_venues = parents[row["parent_id"]]
        named = {v for branch in branches for d, _, v in branch if d == "sportsbook"}
        rule_rows.append(
            {
                **row,
                "branches": branches,
                "source_status": "unobserved_parent" if parent.empty else "observed_parent",
                "field_coverage": _field_coverage(parent, branches),
                "venue_coverage": _venue_requests(named, parent_venues, source_venues),
                "brief_fit": _brief_fit(brief, scope, branches, parent_venues, source_venues),
                "subgroup": describe(subgroup),
                "complement": describe(complement),
            }
        )
    return {
        "parents": [
            {"parent_id": ident, **scope, "evidence": describe(group)}
            for ident, (scope, group, _) in parents.items()
        ],
        "rules": rule_rows,
        "components": [
            {
                "candidate_id": rule,
                "component_id": ident,
                "terms": branch,
                "evidence": describe(group),
            }
            for rule, ident, branch, group in components
        ],
        "membership": membership.to_dict(orient="records"),
        "statistics": tables["signal_statistics"].to_dict(orient="records"),
        "hypotheses": tables["signal_hypotheses"].to_dict(orient="records"),
        "audit": {
            "family_id": family,
            "usage": usage,
            "unresolved_attribution_rows": int(
                canonical["filter_attribution"].attribution_status.ne("resolved").sum()
            ),
            "source_populations": [
                {"execution_status": funding, "product": product, "recorded_candidates": len(idx)}
                for (funding, product), idx in scopes.items()
            ],
            **{
                key: value
                for key, value in inference_audit.items()
                if key
                not in {"category_counts", "shortlist_count", "suppressed_equivalent_candidates"}
            },
        },
    }
