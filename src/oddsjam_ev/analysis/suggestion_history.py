"""Replay suggestion revisions and human dispositions in the existing decision journal."""

from oddsjam_ev.analysis.experiment_config import aware
from oddsjam_ev.analysis.paper_definitions import KEY
from oddsjam_ev.io.source_csv import fingerprint

DISPOSITIONS = {"REJECT", "DEFER", "NO_CHANGE", "MODIFY"}
EVIDENCE_FIELDS = {
    "report",
    "brief",
    "broad_publication",
    "queue_publication",
    "rule",
    "review",
    "guidance",
    "overlap",
    "parent_membership",
    "rule_membership",
    "family",
}
LINK_FIELDS = {
    "definition_version_id",
    "definition_publication_id",
    "test_key",
    "configuration_reference",
    "baseline",
    "protocol_sha256",
    "discovery_publication_id",
    "definition_register_path",
}


def apply_suggestion(event, heads, linked):
    """Validate one append against its exact suggestion version and preceding event."""
    key = event["suggestion_key"]
    if not isinstance(key, str) or not KEY.fullmatch(key):
        raise ValueError("Use a stable lowercase suggestion key.")
    prior = heads.get(key)
    if event["prior_suggestion_event_id"] != (prior["event_id"] if prior else None):
        raise ValueError("Suggestion event history is incomplete.")
    if prior and aware(event["recorded_at"]) < aware(prior["recorded_at"]):
        raise ValueError("Suggestion recording clock moved backwards.")
    action = event["action"]
    payload = event["payload"]
    version = event["suggestion_version_id"]
    if action == "SAVE":
        if not isinstance(payload, dict) or set(payload) != EVIDENCE_FIELDS:
            raise ValueError("Exact suggestion evidence fields are required.")
        previous = prior["suggestion_version_id"] if prior else None
        expected = fingerprint({"key": key, "previous_version": previous, "evidence": payload})
        if version != expected:
            raise ValueError("Suggestion evidence version mismatch.")
    elif prior is None or version != prior["suggestion_version_id"]:
        raise ValueError("Review requires the current exact suggestion version.")
    elif action == "LINK":
        if (
            prior["action"] != "SAVE"
            or not isinstance(payload, dict)
            or set(payload) != LINK_FIELDS
            or payload["definition_version_id"] in linked
        ):
            raise ValueError("Link the reviewed revision to a previously unlinked definition.")
        linked[payload["definition_version_id"]] = event
    elif action not in DISPOSITIONS or payload != {} or action == prior["action"]:
        raise ValueError("Invalid or repeated suggestion disposition.")
    heads[key] = event


def suggestion_diff(previous, current):
    """Return field-level before/after evidence for two pinned revisions."""
    return {
        field: {"before": previous.get(field), "after": current[field]}
        for field in sorted(current)
        if previous.get(field) != current[field]
    }
