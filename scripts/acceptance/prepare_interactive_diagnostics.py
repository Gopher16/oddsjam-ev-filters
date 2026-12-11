"""Publish synthetic R14 fixtures to a new directory for browser acceptance."""

import argparse
import csv
from datetime import UTC, datetime, timedelta
from pathlib import Path

import yaml

from oddsjam_ev.io.ingestion import SourceMetadata, import_csv
from oddsjam_ev.io.snapshots import materialize_snapshot
from oddsjam_ev.pipeline.config import read_config
from oddsjam_ev.pipeline.runner import run_pipeline, utc_now
from scripts.acceptance.prepare_refresh import prepare


def publish(root):
    prepare(root, 48)
    cfg = read_config(root / "pipeline.yaml")
    policy = Path(cfg.canonical_config)
    canonical = yaml.safe_load(policy.read_text())
    canonical["products"]["fixed_odds"].append("Other")
    policy.write_text(yaml.safe_dump(canonical))
    Path(cfg.atlas_config).write_text(
        "contract_version: 1\nmarket_families:\n  Moneyline: moneyline\n"
    )
    with (root / "history.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    for i, row in enumerate(rows):
        placed = datetime(2026, 10, 1, 12, tzinfo=UTC) + timedelta(days=i // 8)
        row.update(
            sportsbook="Book" if i % 4 < 2 else "Other",
            sport=("Basketball", "Football")[i // 12 % 2],
            created_at=placed.isoformat(),
            event_start_date=(placed + timedelta(hours=(1, 3, 6, 25)[i // 2 % 4])).isoformat(),
            percentage=("", "2.8", "3", "3.49", "3.5", "4", "5", "21")[i // 6],
            liquidity=(0, 500, 650, 1200, 2500, 10000)[i // 2 % 6],
            clv="-110" if i % 3 == 0 else "",
            clv_source="synthetic-fair" if i % 3 == 0 else "",
            stake=10 if i % 2 == 0 else 30,
            bet_profit=(12 if i != 46 else 250) if i % 2 == 0 else -30,
            potential_payout=22 if i % 2 == 0 else 66,
        )
    source = root / "visual-history.csv"
    with source.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    import_csv(source, root / "store", SourceMetadata("demo", scope="full"))
    job = root / "visual-job.yaml"
    job.write_text(
        yaml.safe_dump(
            {
                "contract_version": 1,
                "stages": ["visuals"],
                "stage_configs": {
                    "visuals": {
                        "min_performance_wagers": 1,
                        "liquidity_usd_verified": True,
                        "liquidity_evidence": "Synthetic quote sizes in USD",
                        "placement_time_verified": True,
                        "event_time_verified": True,
                        "chronology_evidence": "Synthetic placed and start UTC timestamps",
                        "closing_fair_american_verified": True,
                        "closing_sources": ["synthetic-fair"],
                        "closing_evidence": "Synthetic pre-event fair closing reference",
                    },
                },
            }
        )
    )
    outcome = run_pipeline(
        cfg, snapshot=materialize_snapshot(root / "store"), as_of=utc_now(), research_job=job
    )
    if outcome["exit_code"] != 0:
        raise RuntimeError(f"Synthetic visual publication did not complete: {outcome}")
    config = {
        "artifact_root": cfg.output_root,
        "workspace_shell": True,
        "interactive_diagnostics": True,
        "min_analyzed_wagers": 1,
    }
    (root / "workspace.yaml").write_text(yaml.safe_dump(config))
    (root / "previous.yaml").write_text(
        yaml.safe_dump({**config, "interactive_diagnostics": False})
    )
    print(outcome["run_id"], root / "workspace.yaml")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    publish(parser.parse_args().root.resolve())
