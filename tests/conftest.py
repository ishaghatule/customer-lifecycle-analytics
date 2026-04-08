"""Shared pytest fixtures for customer-lifecycle-analytics tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


@pytest.fixture(scope="session")
def small_dataset():
    """Generate a small synthetic dataset for fast testing."""
    from lifecycle.data.synthetic import generate_dataset

    return generate_dataset(n_users=500, months=3, seed=0)


@pytest.fixture(scope="session")
def users_df(small_dataset):
    """Users DataFrame fixture."""
    return small_dataset["users"]


@pytest.fixture(scope="session")
def orders_df(small_dataset):
    """Orders DataFrame fixture."""
    return small_dataset["orders"]


@pytest.fixture(scope="session")
def events_df(small_dataset):
    """Events DataFrame fixture."""
    return small_dataset["events"]


@pytest.fixture(scope="session")
def minimal_orders_df():
    """Minimal orders DataFrame for unit tests."""
    rng = np.random.default_rng(42)
    n = 500
    user_ids = rng.integers(0, 100, size=n)
    order_dates = pd.date_range("2023-01-01", periods=n, freq="12h")
    totals = rng.lognormal(mean=np.log(25), sigma=0.5, size=n)
    return pd.DataFrame({
        "order_id": np.arange(n),
        "user_id": user_ids,
        "order_date": order_dates,
        "restaurant_id": rng.integers(0, 50, size=n),
        "subtotal": totals * 0.85,
        "delivery_fee": rng.uniform(1.99, 4.99, size=n),
        "tip": rng.uniform(0, 5, size=n),
        "total": totals,
        "discount_amount": rng.choice([0.0, 5.0], size=n, p=[0.85, 0.15]),
        "delivery_time_minutes": rng.integers(20, 60, size=n),
        "rating": rng.choice([1, 2, 3, 4, 5], size=n, p=[0.03, 0.05, 0.10, 0.32, 0.50]),
        "is_first_order": np.zeros(n, dtype=bool),
    })


@pytest.fixture(scope="session")
def minimal_users_df():
    """Minimal users DataFrame for unit tests."""
    rng = np.random.default_rng(42)
    n = 100
    return pd.DataFrame({
        "user_id": np.arange(n),
        "signup_date": pd.date_range("2023-01-01", periods=n, freq="3D"),
        "signup_channel": rng.choice(["organic", "paid_social", "referral", "paid_search"], size=n),
        "city": rng.choice(["SF", "NYC", "Chicago", "LA", "Austin"], size=n),
        "device": rng.choice(["iOS", "Android", "Web"], size=n),
        "first_order_date": pd.date_range("2023-01-05", periods=n, freq="3D"),
        "days_to_first_order": rng.exponential(4, size=n),
    })
