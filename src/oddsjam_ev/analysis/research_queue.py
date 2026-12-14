"""Select prospective review proposals from one unchanged R17 family."""

from collections import defaultdict
from itertools import combinations

import numpy as np

from oddsjam_ev.analysis.review_ranking import classify, components
from oddsjam_ev.io.source_csv import fingerprint

GUIDANCE_FIELDS = {"trigger", "response", "observations", "missing", "reference", "status", "kind"}
GUIDANCE_KINDS = {"manual", "discretionary"}
GUIDANCE_STATUS = {"prospective_hypothesis", "owner_heuristic"}


def _text(value):
    return isinstance(value, str) and 0 < len(value) <= 500 and value == value.strip()


def _minutes(value):
    return type(value) is int and 1 <= value <= 10080


def normalize_queue_policy(raw):
    """Validate optional workload, exact access statements and structured guidance."""
    allowed = {
        "contract_version",
        "slots",
        "max_review_minutes",
        "overlap_limit",
        "breadth",
        "venue_access",
        "review_minutes",
        "guidance",
        "defer",
    }
    if (
        not isinstance(raw, dict)
        or set(raw) - allowed
        or type(raw.get("contract_version")) is not int
        or raw["contract_version"] != 1
    ):
        raise ValueError("Expected a version 1 research queue policy.")
    cfg = {
        "slots": 3,
        "max_review_minutes": None,
        "overlap_limit": 0.5,
        "breadth": None,
        "venue_access": {},
        "review_minutes": {},
        "guidance": {},
        "defer": [],
        **raw,
    }
    if (
        type(cfg["slots"]) is not int
        or not 1 <= cfg["slots"] <= 3
        or cfg["max_review_minutes"] is not None
        and not _minutes(cfg["max_review_minutes"])
        or type(cfg["overlap_limit"]) not in (int, float)
        or not 0 < cfg["overlap_limit"] <= 1
        or cfg["breadth"] not in (None, "broad", "balanced", "specialized")
    ):
        raise ValueError("Invalid queue capacity, breadth or overlap preference.")
    for key in ("venue_access", "review_minutes", "guidance"):
        if not isinstance(cfg[key], dict) or not all(_text(k) for k in cfg[key]):
            raise ValueError(f"Invalid exact identities in {key}.")
    for statement in cfg["venue_access"].values():
        if (
            not isinstance(statement, dict)
            or set(statement) != {"status", "reference"}
            or statement["status"] not in ("reported_access", "unavailable")
            or not _text(statement["reference"])
        ):
            raise ValueError("Venue statements require explicit access status and reference.")
    if any(not _minutes(value) for value in cfg["review_minutes"].values()):
        raise ValueError("Review estimates must be positive whole minutes per week.")
    for cards in cfg["guidance"].values():
        if not isinstance(cards, list) or len(cards) > 12:
            raise ValueError("Declare at most twelve guidance cards per rule.")
        for card in cards:
            if (
                not isinstance(card, dict)
                or set(card) != GUIDANCE_FIELDS
                or not all(_text(value) for value in card.values())
                or card["kind"] not in GUIDANCE_KINDS
                or card["status"] not in GUIDANCE_STATUS
            ):
                raise ValueError(
                    "Every manual card requires a kind, status, trigger, response, "
                    "observations, missing-data response and reference."
                )
        if len(set(map(fingerprint, cards))) != len(cards):
            raise ValueError("Duplicate manual guidance cards.")
    if (
        not isinstance(cfg["defer"], list)
        or not all(_text(k) for k in cfg["defer"])
        or len(set(cfg["defer"])) != len(cfg["defer"])
    ):
        raise ValueError("Deferred rules require unique exact rule IDs.")
    return cfg


def _capacity(cfg, intent):
    slots = cfg["slots"]
    minutes = cfg["max_review_minutes"]
    breadth = cfg["breadth"] or (intent["breadth"] if intent else "balanced")
    if intent:
        if intent["max_tests"]:
            slots = min(slots, intent["max_tests"])
        if intent["review_minutes"]:
            minutes = min(minutes or intent["review_minutes"], intent["review_minutes"])
    return slots, minutes, breadth


def _sets(publication, data):
    members = defaultdict(set)
    for record in publication["membership"]:
        if record["role"] == "subgroup":
            members[record["scope_id"]].add(record["bet_id"])
    data = data.set_index("bet_id")
    memberships, event_groups = {}, {}
    for rule in publication["rules"]:
        ident = rule["candidate_id"]
        bets = data.loc[sorted(members[ident])]
        eligible = bets.loc[bets.diagnostic_eligible]
        known = eligible.loc[
            eligible.namespace.fillna("").astype(str).str.strip().ne("")
            & ~eligible.game_id.fillna("")
            .astype(str)
            .str.strip()
            .isin(("", "<missing>", "<conflict>"))
        ]
        memberships[ident] = set(eligible.index)
        event_groups[ident] = set(zip(known.namespace, known.game_id, strict=True))
    return memberships, event_groups


def _pair(a, b, wagers, events):
    left, right = wagers[a], wagers[b]
    shared = len(left & right)
    shared_events = len(events[a] & events[b])
    return {
        "left": a,
        "right": b,
        "shared_wagers": shared,
        "shared_events": shared_events,
        "wager_overlap": shared / len(left | right) if left or right else None,
        "event_overlap": shared_events / len(events[a] | events[b])
        if events[a] or events[b]
        else None,
        "relationship": (
            "equivalent"
            if left and left == right
            else "nested"
            if left and right and (left < right or right < left)
            else "overlapping"
            if shared or shared_events
            else "no_recorded_overlap"
        ),
    }


def _venues(rule, config, brief_intent):
    rows = []
    for venue in rule["venue_coverage"]:
        name = venue["venue"]
        statement = config["venue_access"].get(name)
        brief_state = (
            brief_intent["access"] if brief_intent and name in brief_intent["venues"] else "unknown"
        )
        state = statement["status"] if statement else brief_state
        if brief_state == "unavailable":
            state = brief_state
        rows.append(
            {
                **venue,
                "access": state,
                "access_reference": (
                    "Pinned research brief"
                    if brief_state != "unknown" and state == brief_state
                    else statement["reference"]
                    if statement
                    else None
                ),
            }
        )
    return rows


def _guidance(rule, cards, publication_id):
    ident = rule["candidate_id"]
    source = {"publication_id": publication_id, "candidate_id": ident}
    scanner = {
        "kind": "scanner",
        "status": "historical_predicate_proposed_scanner_scope",
        "trigger": "An observation meets every term in at least one published branch.",
        "response": "Flag for a prospective paper review using the declared scope.",
        "observations": "Exact venue, product and the source fields in the published branches.",
        "missing": "Hold for review if no branch can be confirmed from available observations.",
        "reference": "Published R17 rule and exact archived predicates.",
    }
    defaults = [
        {
            "kind": "manual",
            "status": "prospective_hypothesis",
            "trigger": "A flagged observation is available for manual review.",
            "response": "Record the decision-time quote, timestamp and the review outcome.",
            "observations": "Venue, market, quoted price and observation timestamp.",
            "missing": "Record which observations are missing and leave the review unresolved.",
            "reference": "R18 prospective capture guidance, roadmap §5.1D.",
        },
        {
            "kind": "discretionary",
            "status": "prospective_hypothesis",
            "trigger": "The proposed scanner scope or available execution context is ambiguous.",
            "response": "Record the reason for holding the observation for further review.",
            "observations": "Available quote, venue context and owner decision rationale.",
            "missing": "Hold the observation and describe the gap.",
            "reference": "R18 prospective capture guidance, roadmap §5.1D.",
        },
    ]
    return [
        {
            **card,
            "source": source,
            "guidance_id": fingerprint({"source": source, **card}),
            "historical_manual_effect": "unmeasured" if card["kind"] != "scanner" else None,
        }
        for card in (scanner, *defaults, *cards)
    ]


def build_research_queue(publication, data, config, intent=None):
    """Retain family provenance while selecting a small queue under declared limits."""
    manifest = publication["manifest"]
    stats = {row["candidate_id"]: row for row in publication["statistics"]}
    rule_ids = set(stats)
    inputs = set(config["review_minutes"]) | set(config["guidance"]) | set(config["defer"])
    if not inputs <= rule_ids:
        raise ValueError("Queue policy refers to a rule outside the pinned publication.")
    slots, capacity, breadth = _capacity(config, intent)
    wagers, events = _sets(publication, data)
    positive = defaultdict(set)
    for test in publication["hypotheses"]:
        if test["direction"] == "positive" and test["exploratory_holm_reject"]:
            positive[test["signal_candidate_id"]].add(test["measure"])
    component_evidence = defaultdict(list)
    for component in publication["components"]:
        component_evidence[component["candidate_id"]].append(component)
    rows = []
    for rule in publication["rules"]:
        ident = rule["candidate_id"]
        raw = stats[ident]
        stat = {key: np.nan if value is None else value for key, value in raw.items()}
        corrected = positive[ident] == {"weighted", "equal_stake"}
        direction, tier = classify(stat, corrected)
        rank = components(stat, direction)
        venues = _venues(rule, config, intent)
        fit = rule["brief_fit"]
        blocks = []
        if tier != "corrected_historical_comparison" or direction != "opportunity":
            blocks.append("Historical support does not qualify for this queue")
        if any(not any(term[0] == "sportsbook" for term in branch) for branch in rule["branches"]):
            blocks.append("At least one branch leaves venue scope open")
        if any(row["status"] != "observed_in_parent" for row in venues):
            blocks.append("Collect source evidence for at least one venue")
        if any(row["access"] != "reported_access" for row in venues):
            blocks.append("At least one named venue has unknown or unavailable access")
        if fit and fit["conflicts"]:
            blocks.append("Conflicts with the pinned research brief")
        if ident in config["defer"]:
            blocks.append("Deferred by queue policy")
        minutes = config["review_minutes"].get(ident)
        if capacity is not None and minutes is None:
            blocks.append("Weekly review estimate is missing")
        rows.append(
            {
                "candidate_id": ident,
                "name": rule["name"],
                "parent_id": rule["parent_id"],
                "product": rule["product"],
                "execution_status": rule["execution_status"],
                "filter_id": rule["filter_id"],
                "branches": rule["branches"],
                "direction": direction,
                "evidence_tier": tier,
                "rank": rank,
                "statistics": raw,
                "venue_coverage": venues,
                "brief_fit": fit,
                "recorded_matches": rule["subgroup"]["candidate_count"],
                "components": component_evidence[ident],
                "review_minutes": minutes,
                "reasons": blocks,
                "setup_status": "requires_owner_review",
                "guidance": _guidance(
                    rule, config["guidance"].get(ident, []), manifest["publication_id"]
                ),
            }
        )

    def ordering(row):
        sid = row["candidate_id"]
        bound = row["rank"]["conservative_pointwise_contrast"]
        scope = (len(row["venue_coverage"]), len(wagers[sid]))
        preference = {
            "broad": tuple(-value for value in scope),
            "balanced": (),
            "specialized": scope,
        }[breadth]
        return (
            bool(row["reasons"]),
            preference,
            -bound if bound is not None else np.inf,
            -row["rank"]["minimum_arm_event_groups"],
            sid,
        )

    ordered = sorted(rows, key=ordering)
    pairs = {
        frozenset((a, b)): _pair(a, b, wagers, events) for a, b in combinations(sorted(rule_ids), 2)
    }
    selected = []
    known_minutes = 0
    unknown_minutes = 0
    for row in ordered:
        if row["reasons"]:
            continue
        ident = row["candidate_id"]
        for other in selected:
            pair = pairs[frozenset((ident, other["candidate_id"]))]
            if (
                pair["relationship"] in ("equivalent", "nested")
                or max(pair["wager_overlap"] or 0, pair["event_overlap"] or 0)
                >= config["overlap_limit"]
            ):
                row["reasons"].append(f"Too much recorded overlap with {other['name']}")
        if len(selected) == slots:
            row["reasons"].append("Queue slot limit reached")
        minutes = row["review_minutes"]
        if capacity is not None and known_minutes + minutes > capacity:
            row["reasons"].append("Weekly review time limit would be exceeded")
        if not row["reasons"]:
            selected.append(row)
            known_minutes += minutes or 0
            unknown_minutes += int(minutes is None)
    return {
        "selected": [row["candidate_id"] for row in selected],
        "rows": ordered,
        "overlap": list(pairs.values()),
        "capacity": {
            "slots": slots,
            "unfilled": slots - len(selected),
            "breadth": breadth,
            "weekly_limit": capacity,
            "known_review_minutes": known_minutes,
            "unknown_estimates": unknown_minutes,
            "overlap_limit": config["overlap_limit"],
        },
        "family": publication["audit"]["family_id"],
        "correction_family": publication["audit"]["correction_family_id"],
        "hypothesis_count": publication["audit"]["hypothesis_count"],
    }
