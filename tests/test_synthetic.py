"""Tests for the synthetic data generator."""

from __future__ import annotations

import pytest

from lifecycle.data.synthetic import generate_dataset


def test_generate_dataset_returns_dict():
    data = generate_dataset(n_users=200, months=2, seed=1)
    assert isinstance(data, dict)
    assert set(data.keys()) == {"users", "events", "orders"}


def test_users_dataframe_schema(small_dataset):
    users = small_dataset["users"]
    required = {"user_id", "signup_date", "signup_channel", "city", "device",
                "first_order_date", "days_to_first_order"}
    assert required.issubset(set(users.columns))


def test_users_count(small_dataset):
    assert len(small_dataset["users"]) == 500


def test_users_channel_distribution(small_dataset):
    channels = small_dataset["users"]["signup_channel"].value_counts(normalize=True)
    assert channels.idxmax() == "organic"


def test_users_device_distribution(small_dataset):
    devices = small_dataset["users"]["device"].value_counts(normalize=True)
    assert devices.idxmax() == "iOS"


def test_conversion_rate(small_dataset):
    users = small_dataset["users"]
    conv = users["first_order_date"].notna().mean()
    assert 0.40 <= conv <= 0.90


def test_orders_schema(small_dataset):
    orders = small_dataset["orders"]
    required = {"order_id", "user_id", "order_date", "restaurant_id", "subtotal",
                "delivery_fee", "tip", "total", "discount_amount",
                "delivery_time_minutes", "rating", "is_first_order"}
    assert required.issubset(set(orders.columns))


def test_orders_positive_totals(small_dataset):
    assert (small_dataset["orders"]["total"] > 0).all()


def test_orders_rating_range(small_dataset):
    assert small_dataset["orders"]["rating"].between(1, 5).all()


def test_events_schema(small_dataset):
    events = small_dataset["events"]
    if len(events) == 0:
        pytest.skip("No events generated for small dataset")
    required = {"event_id", "user_id", "session_id", "event_type", "timestamp"}
    assert required.issubset(set(events.columns))


def test_events_valid_types(small_dataset):
    events = small_dataset["events"]
    if len(events) == 0:
        pytest.skip("No events generated")
    valid = {"app_open", "browse_restaurants", "add_to_cart", "begin_checkout", "complete_order"}
    assert set(events["event_type"].unique()).issubset(valid)


def test_reproducibility():
    d1 = generate_dataset(n_users=100, months=2, seed=99)
    d2 = generate_dataset(n_users=100, months=2, seed=99)
    assert d1["users"]["user_id"].tolist() == d2["users"]["user_id"].tolist()
    assert len(d1["orders"]) == len(d2["orders"])
