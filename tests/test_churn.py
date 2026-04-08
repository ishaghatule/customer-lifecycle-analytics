"""Tests for churn feature engineering and prediction model."""

from __future__ import annotations

import numpy as np
import pytest

from lifecycle.churn.features import build_churn_features
from lifecycle.churn.model import ChurnPredictor


@pytest.fixture
def churn_data(minimal_users_df, minimal_orders_df):
    """Align user_ids between fixtures and return (users, orders)."""
    orders = minimal_orders_df.copy()
    n_users = len(minimal_users_df)
    orders["user_id"] = orders["user_id"] % n_users
    return minimal_users_df, orders


def test_build_features_returns_tuple(churn_data):
    users, orders = churn_data
    X, y, feat_names = build_churn_features(users, orders)
    assert hasattr(X, "shape") and hasattr(y, "shape")
    assert isinstance(feat_names, list)


def test_features_no_null(churn_data):
    users, orders = churn_data
    X, y, _ = build_churn_features(users, orders)
    assert not X.isnull().any().any()


def test_label_is_binary(churn_data):
    users, orders = churn_data
    X, y, _ = build_churn_features(users, orders)
    assert set(y.unique()).issubset({0, 1})


def test_expected_features_present(churn_data):
    users, orders = churn_data
    X, y, feat_names = build_churn_features(users, orders)
    expected = {"tenure_days", "total_orders", "avg_order_value",
                "order_frequency", "frequency_trend"}
    assert expected.issubset(set(feat_names))


def test_predictor_fit_evaluate(churn_data):
    users, orders = churn_data
    X, y, _ = build_churn_features(users, orders)
    if len(y.unique()) < 2:
        pytest.skip("Not enough class diversity")
    predictor = ChurnPredictor(cv_folds=2, random_state=0)
    predictor.fit(X, y, model_type="logistic")
    metrics = predictor.evaluate()
    assert 0 <= metrics["auc_roc"] <= 1.0
    assert 0 <= metrics["f1"] <= 1.0


def test_predictor_feature_importance(churn_data):
    users, orders = churn_data
    X, y, _ = build_churn_features(users, orders)
    if len(y.unique()) < 2:
        pytest.skip("Not enough class diversity")
    predictor = ChurnPredictor(random_state=0)
    predictor.fit(X, y, model_type="logistic")
    imp = predictor.feature_importance()
    assert "feature_name" in imp.columns
    assert imp["rank"].iloc[0] == 1


def test_predict_proba_range(churn_data):
    users, orders = churn_data
    X, y, _ = build_churn_features(users, orders)
    if len(y.unique()) < 2:
        pytest.skip("Not enough class diversity")
    predictor = ChurnPredictor(random_state=0)
    predictor.fit(X, y, model_type="logistic")
    proba = predictor.predict_proba(X.head(10))
    assert len(proba) == 10
    assert (proba >= 0).all() and (proba <= 1).all()


def test_optimal_threshold(churn_data):
    users, orders = churn_data
    X, y, _ = build_churn_features(users, orders)
    if len(y.unique()) < 2:
        pytest.skip("Not enough class diversity")
    predictor = ChurnPredictor(random_state=0)
    predictor.fit(X, y, model_type="logistic")
    result = predictor.find_optimal_threshold(metric="f1")
    assert 0.1 <= result["threshold"] <= 0.9
    assert 0 <= result["f1"] <= 1.0
