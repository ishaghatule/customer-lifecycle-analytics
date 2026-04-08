"""Synthetic data generator for food-delivery marketplace analytics.

Generates realistic user, event, and order data with patterns that mimic
real marketplace dynamics: funnel drop-offs, cohort retention curves,
power-law order distributions, and seasonal effects.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd


def generate_dataset(
    n_users: int = 50000,
    months: int = 12,
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    """Generate a realistic food-delivery marketplace dataset.

    Args:
        n_users: Number of users to generate.
        months: Number of months of history to simulate.
        seed: Random seed for reproducibility.

    Returns:
        Dict with keys 'users', 'events', 'orders', each a DataFrame.

    Example:
        >>> data = generate_dataset(n_users=1000, months=3, seed=0)
        >>> set(data.keys()) == {'users', 'events', 'orders'}
        True
    """
    rng = np.random.default_rng(seed)

    start_date = datetime(2023, 1, 1)
    end_date = start_date + timedelta(days=30 * months)

    users_df = _generate_users(rng, n_users, start_date, end_date)
    orders_df = _generate_orders(rng, users_df, start_date, end_date)
    events_df = _generate_events(rng, users_df, orders_df, start_date, end_date)

    return {"users": users_df, "events": events_df, "orders": orders_df}


# ---------------------------------------------------------------------------
# Users
# ---------------------------------------------------------------------------

def _generate_users(
    rng: np.random.Generator,
    n_users: int,
    start_date: datetime,
    end_date: datetime,
) -> pd.DataFrame:
    """Generate user profiles with realistic signup patterns."""
    total_days = (end_date - start_date).days

    # Signup dates — heavier in earlier months (decay)
    n_months = int(total_days / 30) + 1
    month_weights = np.array([np.exp(-0.05 * m) for m in range(n_months)])
    day_offsets = _weighted_signup_days(rng, n_users, total_days, month_weights)
    signup_dates = [start_date + timedelta(days=int(d)) for d in day_offsets]

    channels = rng.choice(
        ["organic", "paid_social", "referral", "paid_search"],
        size=n_users,
        p=[0.40, 0.25, 0.20, 0.15],
    )
    cities = rng.choice(
        ["SF", "NYC", "Chicago", "LA", "Austin"],
        size=n_users,
        p=[0.18, 0.30, 0.18, 0.24, 0.10],
    )
    devices = rng.choice(
        ["iOS", "Android", "Web"],
        size=n_users,
        p=[0.55, 0.35, 0.10],
    )

    # 70% of signups convert to first order
    converted = rng.random(n_users) < 0.70

    # Days to first order — exponential, median ~3 days
    days_to_first_raw = rng.exponential(scale=4.0, size=n_users)
    channel_speed = {
        "paid_search": 0.7,
        "referral": 0.85,
        "organic": 1.0,
        "paid_social": 1.1,
    }
    days_to_first = np.array(
        [days_to_first_raw[i] * channel_speed[channels[i]] for i in range(n_users)]
    )
    days_to_first = np.clip(days_to_first, 0, 30).astype(float)

    first_order_dates: list[datetime | None] = []
    days_to_first_out: list[float | None] = []
    for i in range(n_users):
        if converted[i]:
            fo_date = signup_dates[i] + timedelta(days=float(days_to_first[i]))
            if fo_date < end_date:
                first_order_dates.append(fo_date)
                days_to_first_out.append(float(days_to_first[i]))
            else:
                first_order_dates.append(None)
                days_to_first_out.append(None)
        else:
            first_order_dates.append(None)
            days_to_first_out.append(None)

    df = pd.DataFrame(
        {
            "user_id": np.arange(n_users),
            "signup_date": signup_dates,
            "signup_channel": channels,
            "city": cities,
            "device": devices,
            "first_order_date": first_order_dates,
            "days_to_first_order": days_to_first_out,
        }
    )
    df["signup_date"] = pd.to_datetime(df["signup_date"])
    df["first_order_date"] = pd.to_datetime(df["first_order_date"])
    return df


def _weighted_signup_days(
    rng: np.random.Generator,
    n: int,
    total_days: int,
    month_weights: np.ndarray,
) -> np.ndarray:
    """Sample day offsets with heavier weight on earlier months."""
    days_per_month = 30
    n_months = len(month_weights)
    month_probs = month_weights / month_weights.sum()
    chosen_months = rng.choice(n_months, size=n, p=month_probs)
    day_within_month = rng.integers(0, days_per_month, size=n)
    day_offsets = chosen_months * days_per_month + day_within_month
    return np.clip(day_offsets, 0, total_days - 1)


# ---------------------------------------------------------------------------
# Orders
# ---------------------------------------------------------------------------

def _generate_orders(
    rng: np.random.Generator,
    users_df: pd.DataFrame,
    start_date: datetime,
    end_date: datetime,
) -> pd.DataFrame:
    """Generate order transactions with realistic frequency patterns."""
    converted_users = users_df[users_df["first_order_date"].notna()].copy()
    total_days = (end_date - start_date).days

    all_orders: list[dict[str, Any]] = []
    order_id = 0
    n_restaurants = 2000

    for _, user in converted_users.iterrows():
        first_order_day = int((user["first_order_date"] - start_date).total_seconds() / 86400)
        available_days = total_days - first_order_day

        if available_days <= 0:
            continue

        base_rate = _sample_user_order_rate(rng, str(user["signup_channel"]))

        days_to_first = user["days_to_first_order"] or 99
        retention_mult = 2.0 if float(days_to_first) <= 3 else 1.0

        channel_retention = {
            "referral": 1.25,
            "organic": 1.0,
            "paid_search": 0.95,
            "paid_social": 0.85,
        }
        effective_rate = base_rate * retention_mult * channel_retention[str(user["signup_channel"])]

        user_orders = _simulate_user_orders(
            rng=rng,
            user_id=int(user["user_id"]),
            first_order_day=first_order_day,
            available_days=available_days,
            effective_rate=effective_rate,
            start_date=start_date,
            n_restaurants=n_restaurants,
            start_order_id=order_id,
        )
        order_id += len(user_orders)
        all_orders.extend(user_orders)

    if not all_orders:
        return pd.DataFrame()

    orders_df = pd.DataFrame(all_orders)
    orders_df["order_date"] = pd.to_datetime(orders_df["order_date"])
    return orders_df


def _sample_user_order_rate(
    rng: np.random.Generator,
    channel: str,
) -> float:
    """Sample per-month order rate from a power-law-ish distribution."""
    u = rng.random()
    if u < 0.50:
        return float(rng.uniform(0.5, 1.5))
    elif u < 0.75:
        return float(rng.uniform(1.5, 3.0))
    elif u < 0.90:
        return float(rng.uniform(3.0, 6.0))
    elif u < 0.97:
        return float(rng.uniform(6.0, 15.0))
    else:
        return float(rng.uniform(15.0, 50.0))


def _simulate_user_orders(
    rng: np.random.Generator,
    user_id: int,
    first_order_day: int,
    available_days: int,
    effective_rate: float,
    start_date: datetime,
    n_restaurants: int,
    start_order_id: int,
) -> list[dict[str, Any]]:
    """Simulate a user's order history with probabilistic, noisy churn dynamics.

    Instead of deterministic monthly churn, simulate realistic gaps in ordering
    by using variable inter-order times and gradual disengagement. This creates
    natural noise and overlap between active/churned users.
    """
    orders: list[dict[str, Any]] = []
    order_id = start_order_id

    # Disengagement curve: probability that user becomes "at-risk" each month
    # At-risk users order less frequently but can still return
    disengagement_probs = [0.05, 0.08, 0.10, 0.12, 0.14, 0.15, 0.16,
                           0.17, 0.17, 0.18, 0.18, 0.18]

    # Once at-risk, probability of re-engagement or permanent churn each month
    at_risk_reactivation_prob = 0.25
    at_risk_permanent_churn_prob = 0.40

    current_day = first_order_day
    month_num = 0
    is_first = True
    is_at_risk = False
    is_permanently_churned = False

    while current_day < first_order_day + available_days and not is_permanently_churned:
        abs_month = int((start_date + timedelta(days=current_day)).month)
        seasonal_mult = 0.85 if abs_month in (6, 7, 8) else (1.1 if abs_month in (10, 11, 12) else 1.0)

        # Check for disengagement transition
        if not is_at_risk:
            diseng_prob = disengagement_probs[min(month_num, len(disengagement_probs) - 1)]
            if rng.random() < diseng_prob:
                is_at_risk = True
        else:
            # At-risk state: can reactivate or permanently churn
            rand = rng.random()
            if rand < at_risk_permanent_churn_prob:
                is_permanently_churned = True
                current_day += 30
                month_num += 1
                continue
            elif rand < at_risk_permanent_churn_prob + at_risk_reactivation_prob:
                is_at_risk = False

        # Adjust effective rate based on engagement state
        state_mult = 0.3 if is_at_risk else 1.0

        days_in_window = min(30, (first_order_day + available_days) - current_day)
        expected_orders = effective_rate * seasonal_mult * state_mult * (days_in_window / 30)
        n_orders = int(rng.poisson(max(0, expected_orders)))

        for _ in range(n_orders):
            day_offset = int(rng.integers(0, days_in_window))
            order_day = current_day + day_offset
            order_dt = start_date + timedelta(days=order_day)
            hour = _sample_order_hour(rng, order_dt.weekday())
            order_dt = order_dt.replace(hour=hour)

            subtotal = float(rng.lognormal(mean=np.log(25), sigma=0.5))
            subtotal = max(5.0, min(200.0, subtotal))
            delivery_fee = round(float(rng.uniform(1.99, 4.99)), 2)
            tip = round(float(rng.uniform(0, subtotal * 0.20)), 2)
            discount = round(float(rng.exponential(1.5)) if rng.random() < 0.15 else 0.0, 2)
            delivery_time = max(15, int(rng.normal(35, 10)))
            rating = _sample_rating(rng)

            orders.append({
                "order_id": order_id,
                "user_id": user_id,
                "order_date": order_dt,
                "restaurant_id": int(rng.integers(0, n_restaurants)),
                "subtotal": round(subtotal, 2),
                "delivery_fee": delivery_fee,
                "tip": tip,
                "total": round(subtotal + delivery_fee + tip - discount, 2),
                "discount_amount": discount,
                "delivery_time_minutes": delivery_time,
                "rating": rating,
                "is_first_order": is_first,
            })
            order_id += 1
            is_first = False

        current_day += 30
        month_num += 1

    return orders


def _sample_order_hour(rng: np.random.Generator, weekday: int) -> int:
    """Sample realistic order hour. Weekend and dinner hours preferred."""
    if weekday >= 5:
        hour_weights = np.array([0, 0, 0, 0, 0, 0, 0.01, 0.02, 0.03, 0.04,
                                  0.05, 0.08, 0.10, 0.08, 0.06, 0.05, 0.06,
                                  0.08, 0.12, 0.10, 0.08, 0.06, 0.04, 0.02])
    else:
        hour_weights = np.array([0, 0, 0, 0, 0, 0, 0, 0.01, 0.02, 0.02,
                                  0.03, 0.06, 0.12, 0.10, 0.05, 0.04, 0.05,
                                  0.10, 0.15, 0.12, 0.07, 0.04, 0.02, 0.01])
    hour_weights = hour_weights / hour_weights.sum()
    return int(rng.choice(24, p=hour_weights))


def _sample_rating(rng: np.random.Generator) -> int:
    """Sample a rating skewed toward high values."""
    return int(rng.choice([1, 2, 3, 4, 5], p=[0.03, 0.05, 0.10, 0.32, 0.50]))


# ---------------------------------------------------------------------------
# Events
# ---------------------------------------------------------------------------

def _generate_events(
    rng: np.random.Generator,
    users_df: pd.DataFrame,
    orders_df: pd.DataFrame,
    start_date: datetime,
    end_date: datetime,
) -> pd.DataFrame:
    """Generate funnel events with realistic drop-off rates."""
    funnel_steps = [
        "app_open",
        "browse_restaurants",
        "add_to_cart",
        "begin_checkout",
        "complete_order",
    ]

    base_conv = {
        "app_open->browse_restaurants": 0.80,
        "browse_restaurants->add_to_cart": 0.45,
        "add_to_cart->begin_checkout": 0.65,
        "begin_checkout->complete_order": 0.78,
    }

    channel_mods: dict[str, dict[str, float]] = {
        "paid_search": {"browse_restaurants->add_to_cart": 1.15, "begin_checkout->complete_order": 1.05},
        "referral": {"app_open->browse_restaurants": 1.05, "add_to_cart->begin_checkout": 1.05},
        "organic": {},
        "paid_social": {"add_to_cart->begin_checkout": 0.92},
    }

    device_mods: dict[str, dict[str, float]] = {
        "Web": {"begin_checkout->complete_order": 0.88},
        "iOS": {"browse_restaurants->add_to_cart": 1.05},
        "Android": {},
    }

    all_events: list[dict[str, Any]] = []
    event_id = 0
    total_days = (end_date - start_date).days

    # Sample up to 30K users for events (performance)
    sample_size = min(len(users_df), 30000)
    active_users = users_df.sample(n=sample_size, random_state=42)

    for _, user in active_users.iterrows():
        channel = str(user["signup_channel"])
        device = str(user["device"])
        n_sessions = max(1, int(rng.poisson(3)))

        signup_day = int((user["signup_date"] - start_date).total_seconds() / 86400)
        signup_day = max(0, min(signup_day, total_days - 1))

        for _ in range(n_sessions):
            session_day = int(rng.integers(signup_day, max(signup_day + 1, total_days)))
            session_dt = start_date + timedelta(days=session_day)
            session_id = str(uuid.uuid4())[:8]
            current_time = session_dt.replace(
                hour=_sample_order_hour(rng, session_dt.weekday()),
                minute=int(rng.integers(0, 60)),
            )

            all_events.append({
                "event_id": event_id,
                "user_id": int(user["user_id"]),
                "session_id": session_id,
                "event_type": "app_open",
                "timestamp": current_time,
                "channel": channel,
                "device": device,
            })
            event_id += 1

            prev_step = "app_open"
            for step in funnel_steps[1:]:
                transition = f"{prev_step}->{step}"
                base = base_conv.get(transition, 1.0)
                ch_mod = channel_mods.get(channel, {}).get(transition, 1.0)
                dev_mod = device_mods.get(device, {}).get(transition, 1.0)
                prob = min(1.0, base * ch_mod * dev_mod)

                if rng.random() < prob:
                    current_time = current_time + timedelta(minutes=int(rng.integers(1, 8)))
                    all_events.append({
                        "event_id": event_id,
                        "user_id": int(user["user_id"]),
                        "session_id": session_id,
                        "event_type": step,
                        "timestamp": current_time,
                        "channel": channel,
                        "device": device,
                    })
                    event_id += 1
                    prev_step = step
                else:
                    break

    events_df = pd.DataFrame(all_events)
    if not events_df.empty:
        events_df["timestamp"] = pd.to_datetime(events_df["timestamp"])
    return events_df
