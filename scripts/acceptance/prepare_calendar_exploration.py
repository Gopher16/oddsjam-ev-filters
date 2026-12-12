"""Publish a small synthetic report for the R15 source-calendar walkthrough."""

import argparse
import csv
from pathlib import Path

import yaml

from oddsjam_ev.io.ingestion import SourceMetadata, import_csv
from oddsjam_ev.io.snapshots import materialize_snapshot
from oddsjam_ev.pipeline.config import read_config
from oddsjam_ev.pipeline.runner import run_pipeline, utc_now
from scripts.acceptance.prepare_refresh import prepare

WAGERS = [
    ("2026-10-31T23:40:00-05:00", "Book", 10, 12),
    ("2026-11-01T01:10:00-05:00", "Book", 10, 12),
    ("2026-11-01T01:40:00-06:00", "Other", 20, -20),
    ("2026-11-01T01:45:00", "Other", 10, 12),
    ("2026-11-03T01:10:00", "Book", 12, -12),
    ("2026-11-03T01:30:00", "Book", 10, 12),
    ("2026-11-06T07:00:00-06:00", "Other", 10, 12),
    ("2026-11-06", "Other", 15, -15),
    ("2026-11-07T07:30:00-06:00", "Book", 30, -30),
]


def publish(root):
    prepare(root, len(WAGERS))
    cfg = read_config(root / "pipeline.yaml")
    policy = Path(cfg.canonical_config)
    canonical = yaml.safe_load(policy.read_text())
    canonical["products"]["fixed_odds"].append("Other")
    policy.write_text(yaml.safe_dump(canonical))
    (root / "atlas_config.yaml").write_text(
        "contract_version: 1\nmarket_families:\n  Moneyline: moneyline\n"
    )
    source = root / "history.csv"
    with source.open() as stream:
        rows = list(csv.DictReader(stream))
    for row, (date, platform, stake, profit) in zip(rows, WAGERS, strict=True):
        row.update(
            created_at=date,
            sportsbook=platform,
            stake=stake,
            bet_profit=profit,
            status="won" if profit > 0 else "lost",
            potential_payout=stake * 2.2,
        )
    with source.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    import_csv(source, root / "store", SourceMetadata("demo", scope="full"))
    job = root / "calendar-job.yaml"
    job.write_text(
        yaml.safe_dump(
            {
                "contract_version": 1,
                "stages": ["visuals"],
                "stage_configs": {"visuals": {"fixed_unit_usd": 5}},
            }
        )
    )
    outcome = run_pipeline(
        cfg, snapshot=materialize_snapshot(root / "store"), as_of=utc_now(), research_job=job
    )
    if outcome["exit_code"] != 0:
        raise RuntimeError(f"Synthetic calendar publication failed: {outcome}")
    flags = {"artifact_root": cfg.output_root, "workspace_shell": True}
    (root / "workspace.yaml").write_text(yaml.safe_dump({**flags, "calendar_exploration": True}))
    (root / "previous.yaml").write_text(yaml.safe_dump(flags))
    print(outcome["run_id"], root / "workspace.yaml")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    publish(parser.parse_args().root.resolve())
