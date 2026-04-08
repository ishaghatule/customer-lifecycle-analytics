"""Funnel conversion analysis for food-delivery marketplace.

Computes step-by-step conversion rates, segment breakdowns,
statistical comparisons, and revenue impact estimates.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats


DEFAULT_STEPS = [
    "app_open",
    "browse_restaurants",
    "add_to_cart",
    "begin_checkout",
    "complete_order",
]


@dataclass
class ChiSquaredResult:
    """Result of a chi-squared funnel comparison test.

    Attributes:
        stat: Chi-squared test statistic.
        p_value: P-value of the test.
        is_significant: Whether p_value < 0.05.
        conversion_a: Conversion rate for group A.
        conversion_b: Conversion rate for group B.
        relative_lift: (conversion_b - conversion_a) / conversion_a.
    """

    stat: float
    p_value: float
    is_significant: bool
    conversion_a: float
    conversion_b: float
    relative_lift: float


@dataclass
class DropoffInsight:
    """Insight about the largest funnel drop-off step.

    Attributes:
        step: Step name where drop-off occurs.
        from_step: Previous step name.
        drop_off_rate: Fraction of users lost at this step.
        users_lost: Absolute number of users lost.
        revenue_impact: Estimated annual revenue impact of this drop-off.
    """

    step: str
    from_step: str
    drop_off_rate: float
    users_lost: int
    revenue_impact: float


class FunnelAnalyzer:
    """Analyzes user conversion funnels for marketplace events.

    Args:
        avg_order_value: Average order value used for revenue impact sizing.
        orders_per_year_per_user: Estimated annual orders for a retained user.

    Example:
        >>> analyzer = FunnelAnalyzer()
        >>> funnel_df = analyzer.compute_funnel(events_df)
    """

    def __init__(
        self,
        avg_order_value: float = 25.0,
        orders_per_year_per_user: float = 12.0,
    ) -> None:
        self.avg_order_value = avg_order_value
        self.orders_per_year_per_user = orders_per_year_per_user

    def compute_funnel(
        self,
        events_df: pd.DataFrame,
        steps: Optional[list[str]] = None,
    ) -> pd.DataFrame:
        """Compute overall funnel conversion at each step.

        Args:
            events_df: DataFrame with columns [user_id, event_type].
            steps: Ordered list of funnel step names. Defaults to standard
                food-delivery funnel.

        Returns:
            DataFrame with columns: step, step_num, users, conversion_rate,
            drop_off_rate, cumulative_conversion.
        """
        if steps is None:
            steps = DEFAULT_STEPS

        rows = []
        top_users: Optional[int] = None

        for i, step in enumerate(steps):
            step_users = int(events_df[events_df["event_type"] == step]["user_id"].nunique())
            if i == 0:
                top_users = step_users

            conversion_rate = step_users / top_users if top_users and top_users > 0 else 0.0

            if i > 0:
                prev_users = rows[i - 1]["users"]
                drop_off_rate = 1.0 - (step_users / prev_users) if prev_users > 0 else 0.0
            else:
                drop_off_rate = 0.0

            rows.append({
                "step": step,
                "step_num": i,
                "users": step_users,
                "conversion_rate": round(conversion_rate, 4),
                "drop_off_rate": round(drop_off_rate, 4),
                "cumulative_conversion": round(conversion_rate, 4),
            })

        return pd.DataFrame(rows)

    def funnel_by_segment(
        self,
        events_df: pd.DataFrame,
        segment_col: str,
        steps: Optional[list[str]] = None,
    ) -> dict[str, pd.DataFrame]:
        """Compute funnel separately for each segment value.

        Args:
            events_df: DataFrame with columns [user_id, event_type, segment_col].
            segment_col: Column to segment by (e.g. 'channel', 'device').
            steps: Ordered funnel steps.

        Returns:
            Dict mapping segment value -> funnel DataFrame.
        """
        if steps is None:
            steps = DEFAULT_STEPS

        segments = events_df[segment_col].dropna().unique()
        result: dict[str, pd.DataFrame] = {}
        for seg in sorted(segments):
            seg_events = events_df[events_df[segment_col] == seg]
            result[str(seg)] = self.compute_funnel(seg_events, steps)
        return result

    def compare_funnels(
        self,
        funnel_a: pd.DataFrame,
        funnel_b: pd.DataFrame,
        step: str,
    ) -> ChiSquaredResult:
        """Compare conversion at a specific funnel step using chi-squared test.

        Args:
            funnel_a: Funnel DataFrame for group A.
            funnel_b: Funnel DataFrame for group B.
            step: Step name at which to compare conversion.

        Returns:
            ChiSquaredResult with stat, p_value, is_significant, and rates.

        Raises:
            ValueError: If step not found in either funnel.
        """
        row_a = funnel_a[funnel_a["step"] == step]
        row_b = funnel_b[funnel_b["step"] == step]
        if row_a.empty or row_b.empty:
            raise ValueError(f"Step '{step}' not found in one or both funnels.")

        users_a = int(row_a["users"].iloc[0])
        users_b = int(row_b["users"].iloc[0])
        top_a = int(funnel_a["users"].iloc[0])
        top_b = int(funnel_b["users"].iloc[0])

        conv_a = users_a / top_a if top_a > 0 else 0.0
        conv_b = users_b / top_b if top_b > 0 else 0.0

        contingency = np.array([
            [users_a, top_a - users_a],
            [users_b, top_b - users_b],
        ])
        chi2, p_val, _, _ = stats.chi2_contingency(contingency, correction=False)
        relative_lift = (conv_b - conv_a) / conv_a if conv_a > 0 else 0.0

        return ChiSquaredResult(
            stat=float(chi2),
            p_value=float(p_val),
            is_significant=bool(p_val < 0.05),
            conversion_a=round(conv_a, 4),
            conversion_b=round(conv_b, 4),
            relative_lift=round(relative_lift, 4),
        )

    def find_biggest_dropoff(self, funnel_df: pd.DataFrame) -> DropoffInsight:
        """Find the funnel step with the largest drop-off and estimate revenue impact.

        Revenue impact = users_lost * annual_orders_per_user * avg_order_value

        Args:
            funnel_df: Funnel DataFrame from compute_funnel().

        Returns:
            DropoffInsight with step details and revenue impact.
        """
        sub = funnel_df.iloc[1:].copy()
        idx = sub["drop_off_rate"].idxmax()
        worst = sub.loc[idx]
        from_step = funnel_df.iloc[int(worst["step_num"]) - 1]["step"]

        users_lost = int(funnel_df.iloc[int(worst["step_num"]) - 1]["users"] - worst["users"])
        revenue_impact = users_lost * self.orders_per_year_per_user * self.avg_order_value

        return DropoffInsight(
            step=str(worst["step"]),
            from_step=str(from_step),
            drop_off_rate=float(worst["drop_off_rate"]),
            users_lost=users_lost,
            revenue_impact=round(revenue_impact, 2),
        )

    def revenue_impact_of_improvement(
        self,
        funnel_df: pd.DataFrame,
        step: str,
        improvement_rates: Optional[list[float]] = None,
    ) -> pd.DataFrame:
        """Estimate revenue impact of improving conversion at a given step.

        Args:
            funnel_df: Funnel DataFrame from compute_funnel().
            step: Step to improve.
            improvement_rates: List of relative improvements to evaluate.
                Defaults to [0.05, 0.10, 0.15].

        Returns:
            DataFrame with columns: improvement_pct, additional_converters,
            additional_annual_revenue.
        """
        if improvement_rates is None:
            improvement_rates = [0.05, 0.10, 0.15]

        row = funnel_df[funnel_df["step"] == step]
        if row.empty:
            raise ValueError(f"Step '{step}' not found.")

        step_idx = int(row["step_num"].iloc[0])
        prev_users = int(funnel_df.iloc[step_idx - 1]["users"]) if step_idx > 0 else int(row["users"].iloc[0])
        current_converted = int(row["users"].iloc[0])
        not_converted = prev_users - current_converted

        rows = []
        for rate in improvement_rates:
            additional = int(not_converted * rate)
            rev = additional * self.orders_per_year_per_user * self.avg_order_value
            rows.append({
                "improvement_pct": f"{int(rate * 100)}%",
                "additional_converters": additional,
                "additional_annual_revenue": round(rev, 2),
            })
        return pd.DataFrame(rows)
