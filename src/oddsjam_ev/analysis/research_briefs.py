"""Version 1 research intent. No questionnaire values execute analytical rules."""

import re
from datetime import date
from decimal import Decimal

from oddsjam_ev.analysis.experiment_config import aware

GOALS = ("discover", "evaluate", "modify")
PRODUCTS = ("fixed_odds", "exchange")
DIMENSIONS = ("sports", "leagues", "markets")
STRENGTHS = ("unrestricted", "hard", "soft", "unknown")
MEASURES = {
    "ev": ("percent",),
    "odds": ("american", "decimal"),
    "horizon": ("hours_before_start",),
    "liquidity": ("single_price_usd", "blended_usd", "same_side_usd", "opposite_side_usd"),
    "width": ("probability_points", "american_points", "venue_ticks"),
}
BRIEF_FIELDS = {
    "name",
    "goal",
    "filter_id",
    "baseline",
    "products",
    "venues",
    "access",
    "sports",
    "leagues",
    "markets",
    "ranges",
    "timing",
    "breadth",
    "max_tests",
    "review_minutes",
    "overlap",
    "evaluation_start",
    "evaluation_end",
    "notes",
    "interpretation",
    "context",
}
SOURCE_FIELDS = {"run_id", "snapshot_id", "canonical_id", "filter_registry_id", "as_of"}
HASH = re.compile(r"[0-9a-f]{64}\Z")
NUMBER = re.compile(r"[+-]?[0-9]{1,20}(?:\.[0-9]{1,15})?\Z")


def _exact(value, fields, label):
    if not isinstance(value, dict) or set(value) != set(fields):
        raise ValueError(f"Invalid {label} fields")


def _text(value, label, limit=140, *, required=False):
    if not isinstance(value, str) or len(value) > limit or (required and not value.strip()):
        raise ValueError(f"Invalid {label}. Limit is {limit} characters.")
    return value.strip()


def _choice(value, choices, label):
    if value not in choices:
        raise ValueError(f"Choose a supported {label}.")
    return value


def _items(items, label):
    if not isinstance(items, list) or len(items) > 100:
        raise ValueError(f"Enter up to 100 values for {label}.")
    return sorted({_text(value, label, required=True) for value in items}, key=str.casefold)


def _bound(raw, key, unit):
    if raw == "":
        return None
    if not isinstance(raw, str) or not NUMBER.fullmatch(raw):
        raise ValueError(f"Use an exact decimal number for {key}.")
    value = Decimal(raw)
    if (
        (key in {"horizon", "liquidity", "width"} and value < 0)
        or (unit == "decimal" and value <= 1)
        or (unit == "american" and (abs(value) < 100 or value % 1))
        or (key == "width" and unit == "venue_ticks" and value % 1)
    ):
        raise ValueError(f"Invalid {key} value for its selected unit.")
    return value


def _range(raw, key):
    _exact(raw, ("strength", "min", "max", "unit"), key)
    strength = _choice(raw["strength"], STRENGTHS, key + " intent")
    unit = _choice(raw["unit"], MEASURES[key], key + " unit")
    low, high = (_bound(raw[field], key, unit) for field in ("min", "max"))
    has_limits = low is not None or high is not None
    if has_limits != (strength in {"hard", "soft"}):
        raise ValueError(f"{key.title()} limits require Hard or Soft and at least one endpoint.")
    if low is not None and high is not None and low > high:
        raise ValueError(f"{key.title()} minimum exceeds maximum.")
    return {
        "strength": strength,
        "min": format(low, "f") if low is not None else "",
        "max": format(high, "f") if high is not None else "",
        "unit": unit,
    }


def _integer(value, name, limit):
    if type(value) is not int or not 0 <= value <= limit:
        raise ValueError(f"{name} must be a whole number between 0 and {limit}.")
    return value


def _date(value):
    if value == "":
        return value
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        raise ValueError("Evaluation dates must use YYYY-MM-DD.")
    return date.fromisoformat(value).isoformat()


def validate_brief(data):
    """Validate exact, inclusive endpoints and preserve explicit intent categories."""
    _exact(data, BRIEF_FIELDS, "brief")
    result = {"name": _text(data["name"], "name", required=True)}
    goal = result["goal"] = _choice(data["goal"], GOALS, "goal")
    filter_id = result["filter_id"] = _text(data["filter_id"], "filter ID")
    baseline = result["baseline"] = _text(data["baseline"], "baseline", 500)
    if (goal == "discover" and (filter_id or baseline)) or (goal != "discover" and not filter_id):
        raise ValueError("Evaluation and modification need a saved filter. Discovery starts fresh.")

    products = result["products"] = _items(data["products"], "products")
    if not products or not set(products) <= set(PRODUCTS):
        raise ValueError("Choose sportsbooks, exchanges, or both.")
    result["venues"] = _items(data["venues"], "venues")
    result["access"] = _choice(
        data["access"], ("unknown", "reported_access", "unavailable"), "venue access"
    )
    if result["access"] != "unknown" and not result["venues"]:
        raise ValueError("Name the venues covered by your access statement.")
    for dimension in DIMENSIONS:
        items = data[dimension]
        _exact(items, ("include", "exclude"), dimension)
        scope = {key: _items(items[key], dimension) for key in ("include", "exclude")}
        if {v.casefold() for v in scope["include"]} & {v.casefold() for v in scope["exclude"]}:
            raise ValueError(f"A {dimension} value cannot be both included and excluded.")
        result[dimension] = scope

    _exact(data["ranges"], MEASURES, "quote range")
    result["ranges"] = {key: _range(data["ranges"][key], key) for key in MEASURES}
    result["timing"] = _choice(data["timing"], ("any", "pre_match", "live", "unknown"), "timing")
    result["breadth"] = _choice(data["breadth"], ("broad", "balanced", "specialized"), "breadth")
    result["max_tests"] = _integer(data["max_tests"], "Maximum active tests", 100)
    result["review_minutes"] = _integer(data["review_minutes"], "Review minutes per week", 10080)
    result["evaluation_start"], result["evaluation_end"] = (
        _date(data[key]) for key in ("evaluation_start", "evaluation_end")
    )
    if result["evaluation_end"] and result["evaluation_start"] > result["evaluation_end"]:
        raise ValueError("Evaluation start follows the end.")
    for key in ("overlap", "context", "notes", "interpretation"):
        result[key] = _text(data[key], key, 4000)
    return result


def validate_source(source):
    _exact(source, SOURCE_FIELDS, "source lineage")
    for key in SOURCE_FIELDS - {"as_of"}:
        if not isinstance(source[key], str) or not HASH.fullmatch(source[key]):
            raise ValueError("Source lineage requires verified publication identifiers.")
    aware(source["as_of"])
    return source


def brief_changes(before, after):
    """List changed questionnaire fields, including each range independently."""
    changes = {
        key: (before.get(key), value)
        for key, value in after.items()
        if key != "ranges" and before.get(key) != value
    }
    for key, value in after["ranges"].items():
        previous = before.get("ranges", {}).get(key)
        if previous != value:
            changes[key] = (previous, value)
    return changes


def initial_intent():
    """Broad optional intent with no presumption of venue access."""
    return {
        "name": "",
        "goal": "discover",
        "filter_id": "",
        "baseline": "",
        "products": list(PRODUCTS),
        "venues": [],
        "access": "unknown",
        **{key: {"include": [], "exclude": []} for key in DIMENSIONS},
        "ranges": {
            key: {"strength": "unrestricted", "min": "", "max": "", "unit": units[0]}
            for key, units in MEASURES.items()
        },
        "timing": "any",
        "breadth": "broad",
        "max_tests": 0,
        "review_minutes": 0,
        "overlap": "",
        "evaluation_start": "",
        "evaluation_end": "",
        "notes": "",
        "interpretation": "",
        "context": "",
    }


def check_venue_products(intent, classified):
    """Reject known incompatibilities and return venues with unresolved classification."""
    kinds = {name.casefold(): kind for kind, names in classified.items() for name in names}
    unknown = []
    for venue in intent["venues"]:
        kind = kinds.get(venue.casefold())
        if kind is None:
            unknown.append(venue)
        elif kind not in intent["products"]:
            raise ValueError(f"{venue} does not match the selected products in this report.")
    return unknown
