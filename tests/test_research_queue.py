"""R18 selection from frozen historical evidence and explicit operating limits."""

import copy

import pandas as pd
import pytest

from oddsjam_ev.analysis.research_queue import build_research_queue, normalize_queue_policy


def frozen_family():
    def rule(name):
        return {
            "candidate_id": name,
            "name": name,
            "parent_id": name + "-parent",
            "execution_status": "paper",
            "product": "exchange" if name == "C" else "fixed_odds",
            "filter_id": None,
            "branches": [[["sportsbook", "==", name]]],
            "subgroup": {"candidate_count": 2},
            "brief_fit": None,
            "venue_coverage": [
                {"venue": name, "status": "observed_in_parent", "reason": "recorded_exact_venue"}
            ],
        }

    membership = {"A": [1, 2], "Nested": [1], "Events": [3, 4], "C": [5, 6], "Conflict": [7]}
    rules = [rule(name) for name in membership]
    stat = {
        "test_status": "approximate_conditional_exploratory",
        "subgroup_weighted_roi": 0.2,
        "subgroup_equal_stake_return": 0.3,
        "complement_weighted_roi": -0.1,
        "complement_equal_stake_return": -0.1,
        "weighted_ci_low": 0.10,
        "equal_stake_ci_low": 0.12,
        "subgroup_groups": 105,
        "complement_groups": 120,
        "subgroup_largest_event_share": 0.02,
        "complement_largest_event_share": 0.03,
    }
    statistics = [{**stat, "candidate_id": name} for name in membership]
    statistics[-1]["subgroup_equal_stake_return"] = -0.1
    statistics[0]["weighted_ci_low"] = 0.20
    hypotheses = [
        {
            "signal_candidate_id": name,
            "measure": measure,
            "direction": direction,
            "exploratory_holm_reject": direction == "positive",
        }
        for name in membership
        for measure in ("weighted", "equal_stake")
        for direction in ("positive", "negative")
    ]
    family = {
        "manifest": {"publication_id": "upstream"},
        "audit": {
            "family_id": "family",
            "correction_family_id": "correction",
            "hypothesis_count": 20,
        },
        "rules": rules,
        "statistics": statistics,
        "hypotheses": hypotheses,
        "components": [],
        "membership": [
            {"scope_id": name, "role": "subgroup", "bet_id": ident}
            for name, members in membership.items()
            for ident in members
        ],
    }
    data = pd.DataFrame(
        {
            "bet_id": range(1, 8),
            "diagnostic_eligible": [True] * 7,
            "namespace": ["source"] * 7,
            "game_id": ["X", "Y", "X", "Y", "Z", "W", "Q"],
        }
    )
    access = {
        name: {"status": "reported_access", "reference": "Synthetic owner fixture"}
        for name in membership
    }
    return family, data, {"contract_version": 1, "venue_access": access}


def test_queue_rejects_nested_redundant_events_and_estimand_conflict():
    family, data, policy = frozen_family()
    before = copy.deepcopy(family)
    result = build_research_queue(family, data, normalize_queue_policy(policy))
    assert result["selected"] == ["A", "C"]
    assert result["capacity"]["unfilled"] == 1
    assert result["hypothesis_count"] == 20
    rows = {row["name"]: row for row in result["rows"]}
    assert any("overlap" in reason for reason in rows["Nested"]["reasons"])
    assert any("overlap" in reason for reason in rows["Events"]["reasons"])
    assert rows["Conflict"]["direction"] == "sizing_or_estimand_conflict"
    pairs = {(r["left"], r["right"]): r for r in result["overlap"]}
    assert pairs["A", "Events"]["shared_events"] == 2
    assert pairs["A", "Events"]["shared_wagers"] == 0
    assert pairs["A", "Nested"]["relationship"] == "nested"
    assert rows["A"]["setup_status"] == "requires_owner_review"
    assert rows["A"]["guidance"][1]["historical_manual_effect"] == "unmeasured"
    assert rows["A"]["guidance"][1]["source"]["publication_id"] == "upstream"
    assert family == before


def test_queue_capacity_access_and_missing_workload_leave_slots_open():
    family, data, policy = frozen_family()
    policy["venue_access"]["C"]["status"] = "unavailable"
    policy.update(max_review_minutes=25, review_minutes={"A": 30, "C": 5})
    result = build_research_queue(family, data, normalize_queue_policy(policy))
    assert not result["selected"]
    assert result["capacity"]["unfilled"] == 3
    rows = {row["name"]: row for row in result["rows"]}
    assert any("time limit" in r for r in rows["A"]["reasons"])
    assert any("access" in r for r in rows["C"]["reasons"])
    assert any("estimate" in r for r in rows["Nested"]["reasons"])


def test_equal_memberships_are_alternatives_even_with_maximum_overlap_limit():
    family, data, policy = frozen_family()
    family["membership"].append({"scope_id": "Nested", "role": "subgroup", "bet_id": 2})
    policy["overlap_limit"] = 1
    result = build_research_queue(family, data, normalize_queue_policy(policy))
    assert result["selected"] == ["A", "C"]
    assert any(p["relationship"] == "equivalent" for p in result["overlap"])


def test_brief_capacity_and_uncaptured_manual_guidance():
    family, data, policy = frozen_family()
    policy["review_minutes"] = {"A": 5, "C": 5}
    policy["guidance"] = {
        "A": [
            {
                "kind": "manual",
                "status": "owner_heuristic",
                "trigger": "Quote changes",
                "response": "Pause review",
                "observations": "Current quote and time",
                "missing": "Record unavailable",
                "reference": "Synthetic prospective owner statement",
            }
        ]
    }
    intent = {
        "max_tests": 1,
        "review_minutes": 10,
        "breadth": "broad",
        "venues": [],
        "access": "unknown",
    }
    result = build_research_queue(family, data, normalize_queue_policy(policy), intent)
    assert result["selected"] == ["A"]
    assert result["capacity"]["slots"] == 1
    assert result["capacity"]["weekly_limit"] == 10
    card = result["rows"][0]["guidance"][-1]
    assert card["status"] == "owner_heuristic"
    assert card["historical_manual_effect"] == "unmeasured"
    policy["guidance"]["A"][0]["status"] = "historically_validated"
    with pytest.raises(ValueError, match="manual card"):
        normalize_queue_policy(policy)
