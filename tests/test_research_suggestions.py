"""Verify mixed journal replay and exact, append-only suggestion revisions."""

import json

import pytest
from test_research_queue_publication import publications

from oddsjam_ev.analysis.suggestion_history import suggestion_diff
from oddsjam_ev.io.decision_register import read_decisions, read_review_journal
from oddsjam_ev.io.research_queue import load_research_queue, publish_research_queue
from oddsjam_ev.io.research_suggestions import (
    record_suggestion_review,
    save_suggestion,
    suggestion_events,
)
from oddsjam_ev.io.source_csv import fingerprint


def test_suggestion_revisions_are_pinned_and_coexist_with_legacy_events(tmp_path):
    run, broad, queue, preferences, pin = publications(tmp_path)
    root = tmp_path / "decisions"
    root.mkdir()
    legacy = {
        "sequence": 1,
        "previous_event_id": None,
        "recommendation_bundle_id": "legacy",
        "proposal_id": "legacy-proposal",
        "to_status": "UNDER_REVIEW",
        "from_status": "PROPOSED",
        "reviewer": "Synthetic reviewer",
        "rationale": "Legacy reason",
        "recorded_at": "2020-01-01T00:00:00Z",
    }
    legacy["event_id"] = fingerprint(legacy)
    (root / "00000001.json").write_text(json.dumps(legacy))
    old = load_research_queue(queue, run, broad)
    candidate = old["selected"][0]
    common = (root, "test-example", run.root, run.result["run_id"], broad)
    first = save_suggestion(*common, queue, candidate, "Owner", "Evaluate", brief_pin=pin)
    assert first["sequence"] == 2
    assert first["previous_event_id"] == legacy["event_id"]
    assert read_decisions(root) == [legacy]
    assert first["payload"]["brief"]["version_id"] == pin[2]
    assert "Private synthetic notes" not in str(first)
    assert first["payload"]["family"]["hypothesis_count"] == 16
    rejected = record_suggestion_review(
        root, "test-example", "REJECT", "Owner", "Need different evidence", first["event_id"]
    )
    assert rejected["suggestion_version_id"] == first["suggestion_version_id"]
    with pytest.raises(ValueError, match="Stale"):
        save_suggestion(
            *common, queue, candidate, "Owner", "Stale", expected=first["event_id"], brief_pin=pin
        )
    with pytest.raises(ValueError, match="no changes"):
        save_suggestion(
            *common,
            queue,
            candidate,
            "Owner",
            "No change",
            expected=rejected["event_id"],
            brief_pin=pin,
        )

    preferences["review_minutes"][candidate] += 1
    second_queue = publish_research_queue(
        run.root, run.result["run_id"], broad, queue.parent, preferences, brief_pin=pin
    )
    current = save_suggestion(
        *common,
        second_queue,
        candidate,
        "Owner",
        "Revised review estimate",
        expected=rejected["event_id"],
        brief_pin=pin,
    )
    delta = suggestion_diff(first["payload"], current["payload"])
    assert {"queue_publication", "review"} <= set(delta)
    assert "rule" not in delta
    assert len(suggestion_events(read_review_journal(root))) == 3
    assert read_decisions(root) == [legacy]
    tampered = root / "00000003.json"
    tampered.write_text(tampered.read_text().replace("Need different evidence", "Changed"))
    with pytest.raises(ValueError, match="integrity"):
        read_decisions(root)
