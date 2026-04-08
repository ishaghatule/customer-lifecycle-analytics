"""Tests for funnel analysis module."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lifecycle.funnel.analysis import FunnelAnalyzer


@pytest.fixture
def sample_events():
    """Build a simple events DataFrame for testing."""
    rng = np.random.default_rng(0)
    steps = ["app_open", "browse_restaurants", "add_to_cart", "begin_checkout", "complete_order"]
    rows = []
    for user_id in range(200):
        channel = rng.choice(["organic", "paid_social", "paid_search", "referral"])
        device = rng.choice(["iOS", "Android", "Web"])
        for i, step in enumerate(steps):
            drop = [0.0, 0.20, 0.55, 0.35, 0.22][i]
            if rng.random() > drop or i == 0:
                rows.append({"user_id": user_id, "event_type": step,
                             "channel": channel, "device": device})
            else:
                break
    return pd.DataFrame(rows)


def test_compute_funnel_shape(sample_events):
    funnel = FunnelAnalyzer().compute_funnel(sample_events)
    assert len(funnel) == 5
    assert {"users", "conversion_rate", "drop_off_rate"}.issubset(funnel.columns)


def test_compute_funnel_monotone(sample_events):
    funnel = FunnelAnalyzer().compute_funnel(sample_events)
    users = funnel["users"].tolist()
    assert all(users[i] >= users[i + 1] for i in range(len(users) - 1))


def test_first_step_full_conversion(sample_events):
    funnel = FunnelAnalyzer().compute_funnel(sample_events)
    assert funnel.iloc[0]["conversion_rate"] == 1.0
    assert funnel.iloc[0]["drop_off_rate"] == 0.0


def test_funnel_by_segment_keys(sample_events):
    result = FunnelAnalyzer().funnel_by_segment(sample_events, "channel")
    assert set(result.keys()) == set(sample_events["channel"].unique())


def test_compare_funnels(sample_events):
    analyzer = FunnelAnalyzer()
    funnels = analyzer.funnel_by_segment(sample_events, "channel")
    channels = list(funnels.keys())
    if len(channels) < 2:
        pytest.skip("Not enough channels")
    result = analyzer.compare_funnels(funnels[channels[0]], funnels[channels[1]], step="add_to_cart")
    assert 0 <= result.p_value <= 1
    assert isinstance(result.is_significant, bool)


def test_find_biggest_dropoff(sample_events):
    analyzer = FunnelAnalyzer()
    funnel = analyzer.compute_funnel(sample_events)
    insight = analyzer.find_biggest_dropoff(funnel)
    assert insight.drop_off_rate > 0
    assert insight.users_lost > 0
    assert insight.revenue_impact > 0


def test_revenue_impact_ordering(sample_events):
    analyzer = FunnelAnalyzer()
    funnel = analyzer.compute_funnel(sample_events)
    insight = analyzer.find_biggest_dropoff(funnel)
    impact = analyzer.revenue_impact_of_improvement(funnel, insight.step)
    revs = impact["additional_annual_revenue"].tolist()
    assert revs[0] < revs[1] < revs[2]
