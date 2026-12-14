"""Exercise the actual synthetic report → R17 → R18 → dashboard pipeline."""

import csv
from dataclasses import asdict, replace
from pathlib import Path

import pytest
import yaml
from streamlit.testing.v1 import AppTest
from test_broad_discovery import ev, policy, rule, term
from test_research_jobs import write_job
from test_weekly_pipeline import setup

from oddsjam_ev.analysis.research_briefs import initial_intent
from oddsjam_ev.dashboard.artifacts import DashboardConfig, load_published_run
from oddsjam_ev.dashboard.pages.research_briefs import _source
from oddsjam_ev.io.broad_discovery import load_broad_discovery, publish_broad_discovery
from oddsjam_ev.io.ingestion import SourceMetadata, import_csv
from oddsjam_ev.io.research_briefs import save_brief
from oddsjam_ev.io.research_queue import load_research_queue, publish_research_queue
from oddsjam_ev.io.snapshots import materialize_snapshot
from oddsjam_ev.pipeline.runner import run_pipeline, utc_now


def publications(tmp_path):
    """Build enough synthetic wagers per arm for the actual R17 policy."""
    config, template, _, _ = setup.__wrapped__(tmp_path)
    canonical = Path(config.canonical_config)
    cfg = yaml.safe_load(canonical.read_text())
    cfg["products"] = {
        "fixed_odds": ["Demo Book", "Comparison Book"],
        "exchange": ["Demo Exchange", "Comparison Exchange"],
        "pickem": [],
    }
    canonical.write_text(yaml.safe_dump(cfg))
    with template.open() as stream:
        base = next(csv.DictReader(stream))
    base.update(percentage="4", sport="Basketball", league="NBA")
    source = tmp_path / "queue-fixture.csv"
    with source.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(base))
        writer.writeheader()
        for venue, population, win_limit in (
            ("Demo Book", "book", 8),
            ("Comparison Book", "book", 2),
            ("Demo Exchange", "exchange", 7),
            ("Comparison Exchange", "exchange", 3),
        ):
            for i in range(110):
                win = i % 10 < win_limit
                writer.writerow(
                    {
                        **base,
                        "sportsbook": venue,
                        "game_id": f"{population}-{i}",
                        "bet_profit": "12" if win else "-10",
                        "status": "won" if win else "lost",
                    }
                )
    store = tmp_path / "queue-store"
    import_csv(source, store, SourceMetadata("synthetic_r18"))
    receipt = run_pipeline(
        config,
        snapshot=materialize_snapshot(store),
        as_of=utc_now(),
        research_job=write_job(tmp_path, stages=["sizing_diagnostics"]),
    )
    assert receipt["exit_code"] == 0, receipt
    root, ident = Path(config.output_root), receipt["run_id"]
    run = load_published_run(root, ident)
    brief_root = tmp_path / "briefs"
    brief = save_brief(
        brief_root,
        {
            **initial_intent(),
            "name": "Synthetic research preference",
            "max_tests": 3,
            "review_minutes": 40,
            "venues": ["Demo Book", "Demo Exchange", "Missing Venue"],
            "notes": "Private synthetic notes",
        },
        _source(run, run.manifests["canonical"]),
    )
    pin = (brief_root, brief["brief_id"], brief["version_id"])
    discovery = publish_broad_discovery(
        root,
        ident,
        tmp_path / "evidence" / "broad",
        policy(
            rule(
                "Book with advertised EV above 3%",
                [term("sportsbook", "Demo Book"), ev(">", "3")],
                funding="paper",
                product="fixed_odds",
            ),
            rule(
                "Book opportunities",
                [term("sportsbook", "Demo Book")],
                funding="paper",
                product="fixed_odds",
            ),
            rule("Exchange opportunities", [term("sportsbook", "Demo Exchange")], funding="paper"),
            rule("Unknown venue", [term("sportsbook", "Missing Venue")], funding="paper"),
        ),
        brief_pin=pin,
    )
    family = load_broad_discovery(discovery, run)
    preferences = {
        "contract_version": 1,
        "venue_access": {
            name: {"status": "reported_access", "reference": "Fictional owner review fixture"}
            for name in ("Demo Book", "Demo Exchange")
        },
        "review_minutes": {r["candidate_id"]: 15 for r in family["rules"]},
    }
    out = tmp_path / "evidence" / "queues"
    queue = publish_research_queue(root, ident, discovery, out, preferences, brief_pin=pin)
    return run, discovery, queue, preferences, pin


def test_research_queue_replay_brief_validation_and_dashboard(tmp_path, monkeypatch):
    run, broad, queue, preferences, pin = publications(tmp_path)
    ident = run.result["run_id"]
    result = load_research_queue(queue, run, broad)
    proposals = [r for r in result["rows"] if r["candidate_id"] in result["selected"]]
    assert {r["product"] for r in proposals} == {"fixed_odds", "exchange"}
    assert result["capacity"]["unfilled"] == 1
    assert result["capacity"]["known_review_minutes"] == 30
    assert any(
        "Too much recorded overlap" in reason for row in result["rows"] for reason in row["reasons"]
    )
    assert result["hypothesis_count"] == 16
    assert "Private synthetic notes" not in str(result)
    assert (
        publish_research_queue(run.root, ident, broad, queue.parent, preferences, brief_pin=pin)
        == queue
    )
    new_brief = save_brief(
        pin[0],
        {**initial_intent(), "name": "Another brief"},
        _source(run, run.manifests["canonical"]),
    )
    with pytest.raises(ValueError, match="exact brief version"):
        publish_research_queue(
            run.root,
            ident,
            broad,
            queue.parent,
            preferences,
            brief_pin=(pin[0], new_brief["brief_id"], new_brief["version_id"]),
        )

    config = tmp_path / "dashboard.yaml"
    evidence = tmp_path / "evidence"
    settings = DashboardConfig(
        artifact_root=str(run.root),
        evidence_root=str(evidence),
        workspace_shell=True,
        broad_discovery_publications={ident: str(broad.relative_to(evidence))},
    )
    config.write_text(yaml.safe_dump(asdict(settings)))
    monkeypatch.setenv("ODDSJAM_DASHBOARD_CONFIG", str(config))
    app = AppTest.from_file(
        Path(__file__).parents[1] / "dashboard/app.py", default_timeout=30
    ).run()
    assert "Research queue" not in [b.label for b in app.button]
    config.write_text(
        yaml.safe_dump(
            asdict(
                replace(
                    settings, research_queue_publications={ident: str(queue.relative_to(evidence))}
                )
            )
        )
    )
    app.run().button(key="task-Opportunities").click().run()
    assert any("Open Research queue above" in item.value for item in app.info)
    assert not any("No verified review queue" in item.value for item in app.info)
    app.run().button(key="task-Research queue").click().run()
    assert not app.error and not app.exception
    assert any(
        "decide which ideas are worth testing on paper" in item.value for item in app.markdown
    )
    assert any("2 of 3 review slots filled" in m.value for m in app.markdown)
    assert any("Scanner setup and manual guidance" == e.label for e in app.expander)
    choose = next(box for box in app.selectbox if box.label == "Inspect a proposal")
    exchange = next(row for row in proposals if row["product"] == "exchange")
    choose.set_value(exchange["candidate_id"]).run()
    next(b for b in app.button if b.label == "Open this rule in Broad hypotheses").click().run()
    assert any(
        s.label == "Inspect a published rule" and s.value == exchange["candidate_id"]
        for s in app.selectbox
    )
    (queue / "queue.json").write_text("{}")
    app.button(key="task-Research queue").click().run()
    assert any("could not be verified" in e.value for e in app.error)
    run.verify()
