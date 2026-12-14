"""Freeze exact R16–R18 evidence and save human suggestion reviews."""

from pathlib import Path

from oddsjam_ev.analysis.suggestion_history import DISPOSITIONS
from oddsjam_ev.dashboard.artifacts import load_published_run
from oddsjam_ev.io.broad_discovery import _pinned_brief, load_broad_discovery
from oddsjam_ev.io.decision_register import append_review_event, read_review_journal
from oddsjam_ev.io.manifests import writer_lock
from oddsjam_ev.io.research_queue import load_research_queue
from oddsjam_ev.io.source_csv import fingerprint


def suggestion_events(events):
    return [row for row in events if row.get("kind") == "RESEARCH_SUGGESTION"]


def current_suggestion(events, key, expected):
    matching = [row for row in suggestion_events(events) if row["suggestion_key"] == key]
    actual = matching[-1]["event_id"] if matching else None
    if actual != expected:
        raise ValueError("Stale suggestion review. Use the latest suggestion event ID.")
    return matching


def append_suggestion(root, events, key, matching, action, payload, actor, rationale):
    prior = matching[-1] if matching else None
    prior_version = prior["suggestion_version_id"] if prior else None
    if action == "SAVE" and matching:
        previous = next(row for row in reversed(matching) if row["action"] == "SAVE")
        if previous["payload"] == payload:
            raise ValueError("The proposed revision has no changes.")
    return append_review_event(
        root,
        events,
        {
            "kind": "RESEARCH_SUGGESTION",
            "contract_version": 1,
            "suggestion_key": key,
            "action": action,
            "prior_suggestion_event_id": prior["event_id"] if prior else None,
            "suggestion_version_id": fingerprint(
                {"key": key, "previous_version": prior_version, "evidence": payload}
            )
            if action == "SAVE"
            else prior_version,
            "payload": payload,
        },
        actor,
        rationale,
    )


def record_suggestion_review(root, key, action, actor, rationale, expected):
    """Record actor-attributed disposition on a single current revision."""
    if action not in DISPOSITIONS:
        raise ValueError("Use reject, defer, no change or modify.")
    with writer_lock(root):
        events = read_review_journal(root)
        matching = current_suggestion(events, key, expected)
        return append_suggestion(root, events, key, matching, action, {}, actor, rationale)


def _revision(report_root, run_id, broad_path, queue_path, candidate, brief_pin):
    run = load_published_run(report_root, run_id)
    queue = load_research_queue(queue_path, run, broad_path)
    broad = load_broad_discovery(broad_path, run)
    rows = [r for r in queue["rows"] if r["candidate_id"] == candidate]
    if len(rows) != 1:
        raise ValueError("Use an exact candidate ID from this research queue.")
    row = rows[0]
    brief = _pinned_brief(run, brief_pin)
    broad_manifest = broad["manifest"]
    queue_manifest = queue["manifest"]
    if (
        brief is not None
        and brief["version_id"] != broad_manifest["specification"]["brief_version_id"]
    ):
        raise ValueError("Use the exact R16 brief version pinned by this R17 publication.")
    brief_ref = broad_manifest["specification"]["brief_version_id"]
    selected = candidate in queue["selected"]
    memberships = {row["parent_id"]: [], candidate: []}
    for entry in broad["membership"]:
        if entry["scope_id"] in memberships:
            memberships[entry["scope_id"]].append(entry["bet_id"])
    spec = run.result["specification"]
    return {
        "report": {
            "run_id": run_id,
            "snapshot_id": spec["snapshot_id"],
            "analysis_cutoff": spec["as_of"],
            "canonical_bundle_id": run.manifests["canonical"]["bundle_id"],
            "atlas_id": run.manifests["atlas"]["atlas_id"],
            "input_manifest_sha256": broad_manifest["specification"]["source"]["manifest_sha256"],
        },
        "brief": {
            "version_id": brief_ref,
            "brief_id": brief["brief_id"] if brief else None,
            "revision": brief["revision"] if brief else None,
        }
        if brief_ref
        else None,
        "broad_publication": {
            "id": broad_manifest["publication_id"],
            "digest": fingerprint(broad_manifest),
        },
        "queue_publication": {
            "id": queue_manifest["publication_id"],
            "digest": fingerprint(queue_manifest),
        },
        "rule": {
            key: row[key]
            for key in (
                "candidate_id",
                "name",
                "parent_id",
                "branches",
                "product",
                "execution_status",
                "filter_id",
            )
        },
        "review": {
            "selected": selected,
            "direction": row["direction"],
            "evidence_tier": row["evidence_tier"],
            "rank": row["rank"],
            "reasons": row["reasons"],
            "coverage": row["venue_coverage"],
            "brief_fit": row["brief_fit"],
            "review_minutes": row["review_minutes"],
            "statistics": row["statistics"],
            "capacity": queue["capacity"],
        },
        "guidance": row["guidance"],
        "overlap": [
            pair for pair in queue["overlap"] if candidate in (pair["left"], pair["right"])
        ],
        "parent_membership": fingerprint(sorted(memberships[row["parent_id"]])),
        "rule_membership": fingerprint(sorted(memberships[candidate])),
        "family": {
            "discovery": queue["family"],
            "correction": queue["correction_family"],
            "hypothesis_count": queue["hypothesis_count"],
        },
    }


def save_suggestion(
    root,
    key,
    report_root,
    run_id,
    broad_path,
    queue_path,
    candidate,
    actor,
    rationale,
    *,
    expected=None,
    brief_pin=None,
):
    """Capture an exact research revision while retaining previous reviews and sources."""
    root, report_root, broad_path, queue_path = (
        Path(path).resolve() for path in (root, report_root, broad_path, queue_path)
    )
    if any(root.is_relative_to(path) for path in (report_root, broad_path, queue_path)):
        raise ValueError("Use an existing private review journal outside source publications.")
    payload = _revision(report_root, run_id, broad_path, queue_path, candidate, brief_pin)
    with writer_lock(root):
        events = read_review_journal(root)
        matching = current_suggestion(events, key, expected)
        return append_suggestion(root, events, key, matching, "SAVE", payload, actor, rationale)
