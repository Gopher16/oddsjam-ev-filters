"""Publish a prospective research queue from one verified R17 family."""

import argparse
from pathlib import Path

import yaml

from oddsjam_ev.io.research_queue import publish_research_queue


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-root", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--broad-publication", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--brief-root", type=Path)
    parser.add_argument("--brief-id")
    parser.add_argument("--brief-version-id")
    args = parser.parse_args()
    pin = (args.brief_root, args.brief_id, args.brief_version_id)
    if any(pin) and not all(pin):
        parser.error("Supply the brief root, ID and version together.")
    try:
        path = publish_research_queue(
            args.report_root,
            args.run_id,
            args.broad_publication,
            args.output_root,
            yaml.safe_load(args.policy.read_text(encoding="utf-8")),
            brief_pin=pin if all(pin) else None,
        )
    except (OSError, TypeError, KeyError, ValueError, yaml.YAMLError) as exc:
        parser.exit(2, f"Research queue failed: {exc}\n")
    print(path)


if __name__ == "__main__":
    main()
