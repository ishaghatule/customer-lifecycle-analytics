"""Churn feature engineering for food-delivery marketplace.

Defines churn as no order in the last N days for users who had
at least 2 prior orders. Builds a rich feature set covering
order history, engagement quality, and acquisition context.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd


def build_churn_features(
    users_df: pd.DataFrame,
    orders_df: pd.DataFrame,
    events_df: Optional[pd.DataFrame] = None,
    churn_window_days: int = 30,
    snapshot_date: Optional[pd.Timestamp] = None,
) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Build churn prediction feature matrix.

    Churn definition: user had >= 2 orders AND no order in the last
    `churn_window_days` days from snapshot_date.

    Args:
        users_df: DataFrame with columns [user_id, signup_date,
            signup_channel, device, city, days_to_first_order].
        orders_df: DataFrame with columns [user_id, order_date, total,
            discount_amount, delivery_time_minutes, rating, restaurant_id].
        events_df: Optional events DataFrame (reserved for future use).
        churn_window_days: Days without order to consider churned.
        snapshot_date: Reference date. Defaults to max order_date.

    Returns:
        Tuple of (X, y, feature_names) where X is the feature DataFrame,
        y is the binary churn label Series, and feature_names is a list
        of column names.

    Example:
        >>> X, y, feat_names = build_churn_features(users_df, orders_df)
        >>> float(y.mean()) > 0  # some churn exists
        True
    """
    orders = orders_df.copy()
    orders["order_date"] = pd.to_datetime(orders["order_date"])
    users = users_df.copy()
    users["signup_date"] = pd.to_datetime(users["signup_date"])

    if snapshot_date is None:
        snapshot_date = orders["order_date"].max()

    # Only include users who have made at least 2 orders
    order_counts = orders.groupby("user_id").size()
    eligible_users = order_counts[order_counts >= 2].index
    orders = orders[orders["user_id"].isin(eligible_users)]

    # Churn label
    last_order = orders.groupby("user_id")["order_date"].max()
    days_since_last = (snapshot_date - last_order).dt.days
    churned = (days_since_last >= churn_window_days).astype(int)

    # Basic order stats
    agg = orders.groupby("user_id").agg(
        total_orders=("order_date", "count"),
        total_spend=("total", "sum"),
        avg_order_value=("total", "mean"),
        std_order_value=("total", "std"),
        avg_delivery_time=("delivery_time_minutes", "mean"),
        avg_rating=("rating", "mean"),
        distinct_restaurants=("restaurant_id", "nunique"),
        first_order_date=("order_date", "min"),
        last_order_date=("order_date", "max"),
    ).reset_index()

    agg["tenure_days"] = (snapshot_date - agg["first_order_date"]).dt.days
    agg["order_frequency"] = agg["total_orders"] / (agg["tenure_days"] / 30 + 1)

    # Historical frequency trend (60-90 vs 90-120 days ago)
    # This captures behavior change without leaking the churn label
    cutoff_60 = snapshot_date - pd.Timedelta(days=60)
    cutoff_90 = snapshot_date - pd.Timedelta(days=90)
    cutoff_120 = snapshot_date - pd.Timedelta(days=120)

    orders_60_90 = (
        orders[(orders["order_date"] >= cutoff_90) & (orders["order_date"] < cutoff_60)]
        .groupby("user_id").size()
        .reindex(agg["user_id"], fill_value=0).values
    )
    orders_90_120 = (
        orders[(orders["order_date"] >= cutoff_120) & (orders["order_date"] < cutoff_90)]
        .groupby("user_id").size()
        .reindex(agg["user_id"], fill_value=0).values
    )
    # Suppress divide-by-zero warning: handled by np.where below
    with np.errstate(divide='ignore', invalid='ignore'):
        freq_ratio = orders_60_90 / orders_90_120
    agg["frequency_trend"] = np.where(
        orders_90_120 > 0,
        freq_ratio,
        np.where(orders_60_90 > 0, 2.0, 1.0),
    )

    # Issue rate
    bad_orders = (
        orders[orders["rating"] <= 2]
        .groupby("user_id").size()
        .reindex(agg["user_id"], fill_value=0).values
    )
    agg["pct_orders_with_issue"] = bad_orders / agg["total_orders"]

    # Reorder rate at same restaurant
    rest_counts = orders.groupby(["user_id", "restaurant_id"]).size().reset_index(name="cnt")
    max_rest = rest_counts.groupby("user_id")["cnt"].max().reindex(agg["user_id"], fill_value=0).values
    agg["pct_reorders_same_restaurant"] = max_rest / agg["total_orders"]

    # Used promo on first order
    first_order_info = orders.sort_values("order_date").groupby("user_id").first().reset_index()
    if "discount_amount" in first_order_info.columns:
        first_order_info["used_promo_on_first_order"] = (first_order_info["discount_amount"] > 0).astype(int)
    else:
        first_order_info["used_promo_on_first_order"] = 0
    agg = agg.merge(first_order_info[["user_id", "used_promo_on_first_order"]], on="user_id", how="left")
    agg["used_promo_on_first_order"] = agg["used_promo_on_first_order"].fillna(0)

    # Merge user attributes
    user_attrs = users[["user_id", "signup_channel", "device", "city", "days_to_first_order"]].copy()
    agg = agg.merge(user_attrs, on="user_id", how="left")
    agg["days_to_first_order"] = agg["days_to_first_order"].fillna(99)

    # One-hot encode
    channel_dummies = pd.get_dummies(agg["signup_channel"], prefix="channel")
    device_dummies = pd.get_dummies(agg["device"], prefix="device")
    city_dummies = pd.get_dummies(agg["city"], prefix="city")
    agg = pd.concat([agg, channel_dummies, device_dummies, city_dummies], axis=1)

    numeric_features = [
        "tenure_days", "total_orders", "total_spend", "avg_order_value",
        "std_order_value", "order_frequency", "frequency_trend",
        "avg_delivery_time", "pct_orders_with_issue", "avg_rating",
        "distinct_restaurants", "pct_reorders_same_restaurant",
        "days_to_first_order", "used_promo_on_first_order",
    ]
    dummy_features = [c for c in agg.columns if c.startswith(("channel_", "device_", "city_"))]
    feature_names = numeric_features + dummy_features

    for f in numeric_features:
        if f not in agg.columns:
            agg[f] = 0.0

    agg["std_order_value"] = agg["std_order_value"].fillna(0)
    agg[feature_names] = agg[feature_names].fillna(0)

    agg = agg.merge(churned.rename("churned").reset_index(), on="user_id", how="left")
    agg["churned"] = agg["churned"].fillna(0).astype(int)

    X = agg[feature_names].copy()
    y = agg["churned"]
    X.index = agg["user_id"].values

    return X, y, feature_names
