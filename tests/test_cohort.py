"""Tests for cohort retention module."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lifecycle.cohort.retention import CohortAnalyzer


@pytest.fixture
def sample_orders():
    """Build orders for cohort testing across 6 months."""
    rng = np.random.default_rng(7)
    rows = []
    order_id = 0
    for user_id in range(300):
        first_date = pd.Timestamp("2023-01-01") + pd.Timedelta(days=int(rng.integers(0, 90)))
        for _ in range(int(rng.integers(1, 8))):
            offset = int(rng.integers(0, 150))
            rows.append({
                "order_id": order_id,
                "user_id": user_id,
                "order_date": first_date + pd.Timedelta(days=offset),
                "total": float(rng.lognormal(np.log(25), 0.5)),
            })
            order_id += 1
    return pd.DataFrame(rows)


def test_cohort_matrix_shape(sample_orders):
    matrix = CohortAnalyzer(min_cohort_size=5).build_cohort_matrix(sample_orders)
    assert matrix.shape[0] > 0
    assert matrix.shape[1] > 0


def test_period_zero_is_one(sample_orders):
    matrix = CohortAnalyzer(min_cohort_size=5).build_cohort_matrix(sample_orders)
    assert (matrix[0] == 1.0).all()


def test_values_in_0_1(sample_orders):
    matrix = CohortAnalyzer(min_cohort_size=5).build_cohort_matrix(sample_orders)
    vals = matrix.values[~np.isnan(matrix.values)]
    assert (vals >= 0).all() and (vals <= 1.0).all()


def test_retention_curve_has_ci(sample_orders):
    matrix = CohortAnalyzer(min_cohort_size=5).build_cohort_matrix(sample_orders)
    curve = CohortAnalyzer().retention_curve(matrix)
    assert "ci_lower" in curve.columns and "ci_upper" in curve.columns
    assert (curve["ci_upper"] >= curve["ci_lower"]).all()


def test_fit_retention_model(sample_orders):
    analyzer = CohortAnalyzer(min_cohort_size=5)
    matrix = analyzer.build_cohort_matrix(sample_orders)
    curve = analyzer.retention_curve(matrix)
    result = analyzer.fit_retention_model(curve)
    assert len(result.projected_values) > 0
    assert 0 <= result.r_squared <= 1.0
    assert "a" in result.params and "b" in result.params
