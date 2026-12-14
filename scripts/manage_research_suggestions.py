"""Record and inspect suggestion revisions in the existing local decision journal."""

import argparse
import json
from pathlib import Path

from oddsjam_ev.io.decision_register import read_review_journal
from oddsjam_ev.io.research_suggestions import (
    record_suggestion_review,
    save_suggestion,
    suggestion_events,
)
from oddsjam_ev.io.suggestion_handoff import link_suggestion


def _review_args(parser, *, require_latest):
    parser.add_argument("--key", required=True)
    parser.add_argument("--actor", required=True)
    parser.add_argument("--rationale", required=True)
    parser.add_argument("--expected-event", required=require_latest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register", type=Path, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    save = commands.add_parser("save", help="Capture a reviewable suggestion revision")
    _review_args(save, require_latest=False)
    save.add_argument("--report-root", type=Path, required=True)
    save.add_argument("--run-id", required=True)
    save.add_argument("--broad", type=Path, required=True)
    save.add_argument("--queue", type=Path, required=True)
    save.add_argument("--candidate-id", required=True)
    save.add_argument("--brief-root", type=Path)
    save.add_argument("--brief-id")
    save.add_argument("--brief-version-id")
    review = commands.add_parser("review", help="Record an owner's rationale on a revision")
    _review_args(review, require_latest=True)
    review.add_argument(
        "--action", choices=["reject", "defer", "no-change", "modify"], required=True
    )
    link = commands.add_parser("link", help="Bind the current revision to verified paper setup")
    _review_args(link, require_latest=True)
    for arg in ("definitions", "definition-register", "discovery", "configuration", "experiments"):
        link.add_argument("--" + arg, type=Path, required=True)
    link.add_argument("--version-id", required=True)
    listing = commands.add_parser("list", help="Read verified suggestion history")
    listing.add_argument("--key")
    args = parser.parse_args()
    try:
        if args.command == "save":
            pin = (args.brief_root, args.brief_id, args.brief_version_id)
            if any(pin) and not all(pin):
                parser.error("Provide the brief root, ID and version together.")
            result = save_suggestion(
                args.register,
                args.key,
                args.report_root,
                args.run_id,
                args.broad,
                args.queue,
                args.candidate_id,
                args.actor,
                args.rationale,
                expected=args.expected_event,
                brief_pin=pin if all(pin) else None,
            )
        elif args.command == "review":
            result = record_suggestion_review(
                args.register,
                args.key,
                args.action.upper().replace("-", "_"),
                args.actor,
                args.rationale,
                args.expected_event,
            )
        elif args.command == "link":
            result = link_suggestion(
                args.register,
                args.key,
                args.expected_event,
                args.actor,
                args.rationale,
                definitions=args.definitions,
                definition_register=args.definition_register,
                version_id=args.version_id,
                discovery=args.discovery,
                configuration=args.configuration,
                experiments=args.experiments,
            )
        else:
            result = [
                row
                for row in suggestion_events(read_review_journal(args.register))
                if args.key is None or row["suggestion_key"] == args.key
            ]
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.exit(2, f"Suggestion request failed: {exc}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
