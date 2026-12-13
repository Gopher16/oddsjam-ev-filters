"""Publish a bounded family of predeclared compound research rules."""

import argparse
import json
from pathlib import Path

import yaml

from oddsjam_ev.analysis.multidimensional_discovery import DiscoveryBudgetExceeded
from oddsjam_ev.analysis.paired_comparison import PrioritizationBudgetExceeded
from oddsjam_ev.io.broad_discovery import publish_broad_discovery


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-root", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--brief-root", type=Path)
    parser.add_argument("--brief-id")
    parser.add_argument("--brief-version-id")
    args = parser.parse_args()
    brief = (args.brief_root, args.brief_id, args.brief_version_id)
    if any(brief) and not all(brief):
        parser.error("Supply all three brief pin arguments together.")
    try:
        output = publish_broad_discovery(
            args.report_root,
            args.run_id,
            args.output_root,
            yaml.safe_load(args.policy.read_text(encoding="utf-8")),
            brief_pin=brief if all(brief) else None,
        )
    except (DiscoveryBudgetExceeded, PrioritizationBudgetExceeded) as exc:
        parser.exit(2, "Broad discovery budget exceeded: " + json.dumps(exc.audit) + "\n")
    except (OSError, ValueError, TypeError, KeyError, AssertionError, yaml.YAMLError) as exc:
        parser.exit(2, f"Broad discovery failed: {exc}\n")
    print(output)


if __name__ == "__main__":
    main()
