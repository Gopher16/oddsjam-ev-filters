"""Independent chronology, eligibility and version checks for monitoring trends."""

import pandas as pd
import pytest

from oddsjam_ev.analysis.study_trends import applied_observations, daily_trends, window_summary


def test_no_backdated_returns_or_pooled_funding():
    def observation(application, mode, group, stake, unit, event, result="won", eligible=True):
        return {
            "application_id": application,
            "execution_mode": mode,
            "eligible_period": eligible,
            "event_namespace": "feed",
            "event_id": group,
            "stake_usd": stake,
            "unit_return": unit,
            "profit_usd": stake * unit if unit is not None else None,
            "result": result,
            "observed_at_utc": "2030-01-01T12:00:00Z",
            "settlement_event_id": event,
            "availability_status": "checked_available",
        }

    rows = [
        observation("a", "paper", "one", 10, 2, "corrected"),
        observation("a", "paper", "one", 20, -1, "settled", "lost"),
        observation("a", "paper", "two", 30, 0, "settled", "push"),
        observation("a", "paper", "three", 5, None, None, "pending"),
        observation("a", "paper", "four", 5, 0, "settled", "void"),
        observation("a", "paper", "five", 50, 5, "corrected", eligible=False),
        observation("b", "paper", "five", 50, 5, "corrected"),
        observation("a", "operator_reported_real_money", "six", 50, 5, "corrected"),
    ]
    report = {
        "monitoring_observations": pd.DataFrame(rows),
        "manifest": {
            "specification": {
                "events": [
                    {"event_id": key, "recorded_at": stamp, "kind": "SETTLE"}
                    for key, stamp in (
                        ("settled", "2030-01-02T02:00:00Z"),
                        ("corrected", "2030-01-03T02:00:00Z"),
                    )
                ]
            }
        },
    }
    scoped = applied_observations(report, "a", "paper")
    start, middle, end = [pd.Timestamp(f"2030-01-0{i}", tz="UTC") for i in (1, 2, 3)]
    early = window_summary(scoped, start, middle)
    assert early["Captured"] == 5
    assert early["Pending as of cutoff"] == 1
    assert early["Settled wagers"] == 2
    assert early["Paper or reported profit (USD)"] == -20
    activity, settlements = daily_trends(scoped, start, end)
    assert activity.captured.tolist() == [5]
    assert settlements.day.tolist() == [middle, end]
    final = settlements.iloc[-1]
    assert final.cumulative_profit_usd == 0
    assert final.weighted_roi == 0
    assert final.equal_stake_return == pytest.approx(1 / 3)
    assert final.event_groups == 2
    assert final.largest_event_stake_share == pytest.approx(0.5)
    assert window_summary(scoped, start, start)["Stake-weighted ROI"] is None
