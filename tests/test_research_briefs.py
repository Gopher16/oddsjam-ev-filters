"""Validate research intent, private append-only revisions and source pinning."""

import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from oddsjam_ev.analysis.research_briefs import (
    brief_changes,
    check_venue_products,
    initial_intent,
    validate_brief,
)
from oddsjam_ev.io.research_briefs import brief_catalogue, load_brief, save_brief

SOURCE = {
    "run_id": "a" * 64,
    "snapshot_id": "b" * 64,
    "canonical_id": "c" * 64,
    "filter_registry_id": "d" * 64,
    "as_of": "2026-12-12T13:00:00Z",
}


def test_broad_defaults_and_literal_notes():
    brief = validate_brief({**initial_intent(), "name": "Broad", "notes": "EV above 2.5%?"})
    assert all(
        brief[key] == {"include": [], "exclude": []} for key in ("sports", "leagues", "markets")
    )
    assert brief["access"] == "unknown"
    assert brief["ranges"]["ev"] == {
        "strength": "unrestricted",
        "min": "",
        "max": "",
        "unit": "percent",
    }
    assert brief["interpretation"] == ""
    assert brief["notes"] == "EV above 2.5%?"


def test_exact_constraints_and_incompatible_products():
    data = {**initial_intent(), "name": "Venues", "products": ["exchange"], "venues": ["Book"]}
    data["ranges"]["ev"].update(strength="hard", min="2.500000000000001")
    brief = validate_brief(data)
    assert brief["ranges"]["ev"]["min"] == "2.500000000000001"
    with pytest.raises(ValueError, match="selected products"):
        check_venue_products(brief, {"fixed_odds": ["Book"]})
    assert check_venue_products(brief, {}) == ["Book"]
    data["ranges"]["ev"]["strength"] = "unknown"
    with pytest.raises(ValueError, match="Hard or Soft"):
        validate_brief(data)


@pytest.mark.parametrize(
    "updates",
    [
        {"ranges": {"settlement_order": "supported"}},
        {"goal": "modify"},
        {"baseline": "stale baseline on discovery"},
        {"products": ["pickem"]},
        {"sports": {"include": ["NBA"], "exclude": ["nba"]}},
        {"evaluation_start": "2026-12-13", "evaluation_end": "2026-12-12"},
    ],
)
def test_invalid_intent_is_rejected(updates):
    with pytest.raises(ValueError):
        validate_brief({**initial_intent(), "name": "Test", **updates})


def test_versions_history_replay_and_tampering(tmp_path):
    root = tmp_path / "private"
    original = {**initial_intent(), "name": "Versioned brief"}
    one = save_brief(root, original, SOURCE)
    parent = {"brief_id": one["brief_id"], "previous_version_id": one["version_id"]}
    assert save_brief(root, original, SOURCE, **parent) == one
    changed = {**original, "breadth": "specialized"}
    new_source = {**SOURCE, "run_id": "e" * 64}
    two = save_brief(root, changed, new_source, **parent)
    assert load_brief(root, one["brief_id"]) == [one, two]
    assert brief_catalogue(root) == [two]
    assert brief_changes(one["intent"], two["intent"]) == {"breadth": ("broad", "specialized")}
    assert two["source"] == new_source
    with pytest.raises(ValueError, match="changed"):
        save_brief(root, changed, SOURCE, **parent)
    path = root / one["brief_id"] / "000002.json"
    assert path.stat().st_mode & 0o777 == 0o600
    path.write_text(json.dumps({**two, "previous_version_id": None}))
    with pytest.raises(ValueError, match="integrity"):
        brief_catalogue(root)


def test_concurrent_revisions_allow_only_one_successor(tmp_path):
    original = {**initial_intent(), "name": "Concurrent"}
    one = save_brief(tmp_path, original, SOURCE)

    def revise(breadth):
        try:
            return save_brief(
                tmp_path,
                {**original, "breadth": breadth},
                SOURCE,
                brief_id=one["brief_id"],
                previous_version_id=one["version_id"],
            )
        except ValueError:
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(revise, ["balanced", "specialized"]))
    assert sum(item is not None for item in outcomes) == 1
    assert len(load_brief(tmp_path, one["brief_id"])) == 2
