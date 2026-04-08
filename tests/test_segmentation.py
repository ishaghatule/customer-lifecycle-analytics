"""Tests for RFM and behavioral clustering modules."""

from __future__ import annotations

import numpy as np
import pytest

from lifecycle.segmentation.rfm import RFMSegmenter
from lifecycle.segmentation.clustering import BehavioralSegmenter


def test_rfm_schema(minimal_orders_df):
    rfm = RFMSegmenter().compute_rfm(minimal_orders_df)
    expected = {"user_id", "recency_days", "frequency", "monetary_avg",
                "R_score", "F_score", "M_score", "rfm_segment"}
    assert expected.issubset(set(rfm.columns))


def test_rfm_scores_range(minimal_orders_df):
    rfm = RFMSegmenter().compute_rfm(minimal_orders_df)
    for col in ["R_score", "F_score", "M_score"]:
        assert rfm[col].between(1, 5).all()


def test_rfm_segments_populated(minimal_orders_df):
    rfm = RFMSegmenter().compute_rfm(minimal_orders_df)
    assert rfm["rfm_segment"].notna().all()
    assert rfm["rfm_segment"].nunique() >= 3


def test_rfm_summary_columns(minimal_orders_df):
    segmenter = RFMSegmenter()
    rfm = segmenter.compute_rfm(minimal_orders_df)
    summary = segmenter.segment_summary(rfm)
    assert {"rfm_segment", "count", "pct_of_users", "total_revenue"}.issubset(set(summary.columns))


def test_rfm_pct_sums_100(minimal_orders_df):
    segmenter = RFMSegmenter()
    rfm = segmenter.compute_rfm(minimal_orders_df)
    summary = segmenter.segment_summary(rfm)
    assert abs(summary["pct_of_users"].sum() - 100.0) < 1.0


def test_behavioral_prepare_features(minimal_orders_df):
    features = BehavioralSegmenter().prepare_features(minimal_orders_df)
    assert len(features) > 0
    assert not features.isnull().all().any()


def test_behavioral_fit_labels(minimal_orders_df):
    seg = BehavioralSegmenter()
    features = seg.prepare_features(minimal_orders_df)
    labels = seg.fit(features, k=3)
    assert len(labels) == len(features)
    assert set(np.unique(labels)).issubset(set(range(3)))


def test_behavioral_profile_shape(minimal_orders_df):
    seg = BehavioralSegmenter()
    features = seg.prepare_features(minimal_orders_df)
    labels = seg.fit(features, k=3)
    profile = seg.profile_clusters(features, labels)
    assert len(profile) == 3
    assert "cluster" in profile.columns and "size" in profile.columns
