"""R17 exact partitions, full Holm accounting and verified publication."""

from dataclasses import asdict, replace
from pathlib import Path

import pandas as pd
import pytest
import yaml
from streamlit.testing.v1 import AppTest
from test_research_job_pipeline import setup  # noqa: F401
from test_research_jobs import write_job
from test_sizing_diagnostics import inputs
from test_within_filter_discovery import fixture

from oddsjam_ev.analysis.broad_discovery import build_broad_discovery, normalize_policy
from oddsjam_ev.analysis.multidimensional_discovery import DiscoveryBudgetExceeded
from oddsjam_ev.analysis.research_briefs import initial_intent
from oddsjam_ev.analysis.sizing_diagnostics import SizingDiagnosticsConfig, build_sizing_diagnostics
from oddsjam_ev.dashboard.artifacts import DashboardConfig, load_published_run
from oddsjam_ev.dashboard.pages.research_briefs import _source
from oddsjam_ev.io.broad_discovery import load_broad_discovery, publish_broad_discovery
from oddsjam_ev.io.research_briefs import save_brief
from oddsjam_ev.pipeline.runner import run_pipeline


def term(dimension, value):
    return {"dimension": dimension, "operator": "==", "value": value}


def ev(operator, endpoint):
    return {
        "dimension": "advertised_ev_percent",
        "operator": operator,
        "endpoint": endpoint,
        "units": "percentage_points",
    }


def rule(name, *branches, product="exchange", funding="real_money", filter_id=None):
    parent = {"execution_status": funding, "product": product}
    if filter_id is not None:
        parent["filter_id"] = filter_id
    return {"name": name, "parent": parent, "branches": list(branches)}


def policy(*rules, **limits):
    return {
        "contract_version": 1,
        "max_scan_rows": 10000,
        "max_memberships": 10000,
        "rules": list(rules),
        **limits,
    }


def test_exact_overlap_disjoint_and_saved_filter_with_empty_scope():
    source, dimensions, data, sizing = fixture()
    dimensions["league"] = "NBA"
    dimensions.loc[3, "league"] = "<missing>"
    broad = rule("Broad", [term("sportsbook", "Novig")], [term("league", "NBA"), ev(">=", "3")])
    disjoint = rule("Disjoint", [ev("<", "3")], [ev(">", "3"), term("league", "NBA")])
    saved = rule("Saved", [term("sportsbook", "Other")], filter_id="b")
    absent = rule(
        "Absent", [term("sportsbook", "Unobserved")], funding="paper", product="fixed_odds"
    )
    intent = {**initial_intent(), "venues": ["Novig", "Unobserved"], "notes": "Private note"}
    result = build_broad_discovery(
        source,
        dimensions,
        data,
        normalize_policy(policy(broad, disjoint, saved, absent)),
        sizing,
        {"source": "fixture"},
        {"intent": intent},
    )
    rules = {r["name"]: r for r in result["rules"]}
    row = rules["Broad"]
    assert row["subgroup"]["eligible_stake_usd"] == pytest.approx(60)
    assert row["subgroup"]["stake_weighted_roi"] == pytest.approx(10 / 60)
    assert row["subgroup"]["equal_stake_mean_return"] == pytest.approx((1 - 0.5 + 1 / 3) / 3)
    assert row["complement"]["stake_weighted_roi"] == pytest.approx(-0.5)
    components = [c for c in result["components"] if c["candidate_id"] == row["candidate_id"]]
    assert [c["evidence"]["candidate_count"] for c in components] == [2, 2]
    coverage = {r["field"]: r["available"] for r in row["field_coverage"]}
    assert coverage == {"advertised_ev_percent": 4, "league": 3, "sportsbook": 4}
    assert rules["Disjoint"]["subgroup"]["candidate_count"] == 2
    assert rules["Saved"]["subgroup"]["candidate_count"] == 1
    assert rules["Saved"]["complement"]["candidate_count"] == 0
    assert rules["Absent"]["source_status"] == "unobserved_parent"
    assert rules["Absent"]["venue_coverage"][0]["status"] == "data_collection_required"
    assert row["brief_fit"]["owner_reported_access"] == "unknown"
    assert "Research notes" in row["brief_fit"]["unevaluated"]
    assert "Private note" not in str(result)
    assert len(result["hypotheses"]) == 16
    assert all(h["placeholder_in_correction"] for h in result["hypotheses"])


def test_complete_holm_is_derived_from_rule_with_adverse_and_unavailable_results():
    count = 110
    profits = tuple(v for i in range(count) for v in (-3 + i / 200, 3 + i / 100))
    source, link = inputs((10.0,) * (2 * count), profits)
    bets = source["bet_facts"]
    bets["percentage"] = "4"
    bets["game_id"] = [f"g{i // 2}" for i in range(2 * count)]
    dimensions = bets[["bet_id"]].assign(
        sportsbook=["A", "B"] * count, sport="basketball", league="NBA", market_family="total"
    )
    sizing = SizingDiagnosticsConfig()
    diag = build_sizing_diagnostics(source, link, sizing)["candidate_diagnostics"]
    adverse = rule("Adverse", [term("sportsbook", "A")], [ev(">", "3"), term("sportsbook", "A")])
    no_data = rule("Unavailable", [term("sportsbook", "C")])
    result = build_broad_discovery(
        source,
        dimensions,
        diag,
        normalize_policy(policy(adverse, no_data)),
        sizing,
        {"s": "v"},
    )
    tests = pd.DataFrame(result["hypotheses"])
    rejected = tests.loc[tests.exploratory_holm_reject]
    assert list(rejected.direction) == ["negative", "negative"]
    assert set(rejected.measure) == {"weighted", "equal_stake"}
    assert tests.family_size.eq(8).all()
    assert tests.placeholder_in_correction.sum() == 4
    first = tests.raw_pvalue.idxmin()
    assert tests.loc[first, "holm_pvalue"] == pytest.approx(tests.loc[first, "raw_pvalue"] * 8)
    assert not any(row["validated"] or row["production_authorized"] for row in result["statistics"])


@pytest.mark.parametrize("budget", ["max_scan_rows", "max_memberships"])
def test_budget_fails_before_family_evaluation(budget):
    source, dimensions, data, sizing = fixture()
    dimensions["league"] = "NBA"
    declared = policy(rule("Broad", [term("sportsbook", "Novig")]), **{budget: 1})
    with pytest.raises(DiscoveryBudgetExceeded):
        build_broad_discovery(source, dimensions, data, normalize_policy(declared), sizing, {})


def test_duplicates_and_policy_order():
    first = rule("First", [term("sportsbook", "A")], [ev(">", "3.00")])
    reversed_rule = rule("First", [ev(">", "3")], [term("sportsbook", "A")])
    assert normalize_policy(policy(first)) == normalize_policy(policy(reversed_rule))
    with pytest.raises(ValueError, match="Duplicate rule"):
        normalize_policy(policy(first, {**reversed_rule, "name": "Duplicate"}))


def test_verified_brief_replay_and_dashboard_attachment(setup, tmp_path, monkeypatch):  # noqa: F811
    cfg, _, snapshot, cutoff = setup
    receipt = run_pipeline(
        cfg,
        snapshot=snapshot,
        as_of=cutoff,
        research_job=write_job(tmp_path, stages=["sizing_diagnostics"]),
    )
    assert receipt["exit_code"] == 0, receipt
    root, run_id = Path(cfg.output_root), receipt["run_id"]
    run = load_published_run(root, run_id)
    brief_root = tmp_path / "private-briefs"
    intent = {
        **initial_intent(),
        "name": "Demo",
        "notes": "Private questionnaire text",
        "venues": ["Book", "Missing Venue"],
    }
    brief = save_brief(brief_root, intent, _source(run, run.manifests["canonical"]))
    pin = (brief_root, brief["brief_id"], brief["version_id"])
    declared = policy(
        rule("Book only", [term("sportsbook", "Book")], product="fixed_odds", funding="paper")
    )
    out = tmp_path / "published"
    with pytest.raises(DiscoveryBudgetExceeded):
        publish_broad_discovery(root, run_id, out, {**declared, "max_scan_rows": 1})
    assert not out.exists()
    published = publish_broad_discovery(root, run_id, out, declared, brief_pin=pin)
    assert publish_broad_discovery(root, run_id, out, declared, brief_pin=pin) == published
    loaded = load_broad_discovery(published, run)
    assert "Private questionnaire text" not in str(loaded)
    assert len(loaded["hypotheses"]) == 4
    assert loaded["manifest"]["specification"]["brief_version_id"] == pin[2]
    with pytest.raises(ValueError, match="unavailable"):
        publish_broad_discovery(root, run_id, out, declared, brief_pin=(*pin[:2], "0" * 64))
    run.verify()

    config = tmp_path / "dashboard.yaml"
    settings = DashboardConfig(artifact_root=str(root), evidence_root=str(out))
    config.write_text(yaml.safe_dump(asdict(settings)))
    monkeypatch.setenv("ODDSJAM_DASHBOARD_CONFIG", str(config))
    app = AppTest.from_file(
        Path(__file__).parents[1] / "dashboard" / "app.py", default_timeout=30
    ).run()

    def choose():
        return next(widget for widget in app.selectbox if widget.label == "Explore")

    assert "Broad hypotheses" not in choose().options
    config.write_text(
        yaml.safe_dump(
            asdict(replace(settings, broad_discovery_publications={run_id: published.name}))
        )
    )
    app.run()
    choose().select("Broad hypotheses").run()
    assert not app.error and not app.exception
    assert any("No rule showed" in item.value for item in app.info)
    assert any("Fit to the pinned research brief" == item.label for item in app.expander)

    output = published / "results.json"
    output.write_text("{}")
    app.run()
    assert any("could not be verified" in item.value for item in app.error)
    with pytest.raises(ValueError):
        load_broad_discovery(published, run)
