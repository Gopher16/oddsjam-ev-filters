"""Declared branches preserve exact thresholds, order independence and missingness."""

import pandas as pd
import pytest

from oddsjam_ev.analysis.compound_predicates import branch_masks, normalize_branches
from oddsjam_ev.analysis.multidimensional_config import EV_DIMENSION


def category(dimension, value):
    return {"dimension": dimension, "operator": "==", "value": value}


def ev(cutoff, op=">"):
    return {
        "dimension": EV_DIMENSION,
        "operator": op,
        "endpoint": cutoff,
        "units": "percentage_points",
    }


def test_canonical_rule_ignores_branch_term_order_and_endpoint_format():
    venue = category("sportsbook", "Book")
    other = category("sportsbook", "Other")
    first = [[venue, ev("3.00")], [other]]
    second = [[other], [ev("3"), venue]]
    assert normalize_branches(first) == normalize_branches(second)


def test_components_overlap_without_widening_missing_or_rounding_ev():
    frame = pd.DataFrame(
        {
            "sportsbook": ["Book", "Book", "Other", "Other", "Book", pd.NA],
            "market_family": ["total", "total", "spread", "total", pd.NA, "total"],
            "percentage": ["3", "3.000000001", "4", "", None, "5"],
        },
        index=["a", "b", "c", "d", "e", "f"],
    )
    masks = branch_masks(
        frame,
        normalize_branches(
            [
                [category("sportsbook", "Book"), ev("3")],
                [category("market_family", "total"), ev("3", ">=")],
            ]
        ),
    )
    members = {tuple(mask.loc[mask].index) for mask in masks}
    assert members == {("b",), ("a", "b", "f")}
    assert (masks[0] & masks[1]).sum() == 1
    assert (masks[0] | masks[1]).sum() == 3


@pytest.mark.parametrize(
    "raw",
    [
        [],
        [[]],
        [[category("sportsbook", "Book")]] * 5,
        [[category("sportsbook", "Book")]] * 2,
        [[category("sport", "<missing>")]],
        [[category("sport", "Basketball"), category("sport", "Football")]],
        [[category("profit", "10")]],
        [[ev(3)]],
        [[ev("0.03") | {"units": "fraction"}]],
    ],
)
def test_invalid_or_undeclared_rule_is_rejected(raw):
    with pytest.raises(ValueError):
        normalize_branches(raw)
