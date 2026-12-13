"""Structured, exact predicate branches shared by broader research rules."""

import pandas as pd

from oddsjam_ev.analysis.continuous_ev import OPERATORS, ev_threshold
from oddsjam_ev.analysis.multidimensional_config import EV_DIMENSION, _endpoint
from oddsjam_ev.analysis.multidimensional_discovery import MISSING

CATEGORIES = {"sportsbook", "sport", "league", "market_family"}
UNAVAILABLE = MISSING | {"<unavailable>", "<unknown>"}


def normalize_branches(raw):
    """Canonicalize explicit OR branches of AND terms for stable identities."""
    if not isinstance(raw, (list, tuple)) or not 1 <= len(raw) <= 4:
        raise ValueError("A compound rule requires one to four branches.")
    branches = []
    for branch in raw:
        if not isinstance(branch, (list, tuple)) or not 1 <= len(branch) <= 3:
            raise ValueError("Each rule branch requires one to three terms.")
        terms = []
        categories = set()
        for term in branch:
            if not isinstance(term, dict):
                raise ValueError("A rule term requires structured fields.")
            dimension = term.get("dimension")
            operator = term.get("operator")
            if dimension == EV_DIMENSION:
                if (
                    set(term) != {"dimension", "operator", "endpoint", "units"}
                    or term["units"] != "percentage_points"
                    or not isinstance(operator, str)
                    or operator not in OPERATORS
                ):
                    raise ValueError(
                        "EV terms require an exact operator and percentage-point endpoint."
                    )
                terms.append((dimension, operator, _endpoint(term["endpoint"])))
            elif isinstance(dimension, str) and dimension in CATEGORIES:
                value = term.get("value")
                if (
                    set(term) != {"dimension", "operator", "value"}
                    or operator != "=="
                    or not isinstance(value, str)
                    or not 1 <= len(value) <= 140
                    or value != value.strip()
                    or value.casefold() in UNAVAILABLE
                    or dimension in categories
                ):
                    raise ValueError(
                        "Category terms require a single exact observed value per dimension."
                    )
                categories.add(dimension)
                terms.append((dimension, "==", value))
            else:
                raise ValueError("Unsupported rule dimension.")
        if len(set(terms)) != len(terms):
            raise ValueError("Duplicate rule term.")
        branches.append(tuple(sorted(terms)))
    if len(set(branches)) != len(branches):
        raise ValueError("Duplicate rule branch.")
    return tuple(sorted(branches))


def branch_masks(frame: pd.DataFrame, branches) -> tuple[pd.Series, ...]:
    """Return exact component memberships over the same indexed rows."""
    matches = []
    evaluated = {}
    for branch in branches:
        selected = pd.Series(True, index=frame.index)
        for term in branch:
            if term not in evaluated:
                dimension, operator, value = term
                if dimension == EV_DIMENSION:
                    evaluated[term] = ev_threshold(frame["percentage"], operator, value)
                else:
                    evaluated[term] = frame[dimension].eq(value).fillna(False)
            selected &= evaluated[term]
        matches.append(selected)
    return tuple(matches)
