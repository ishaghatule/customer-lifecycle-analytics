"""Cohort retention analysis for food-delivery marketplace.

Builds cohort matrices, fits retention models, and provides
statistical comparisons between cohorts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from scipy import optimize, stats


@dataclass
class RetentionModelResult:
    """Result of fitting a retention curve model.

    Attributes:
        model_type: Name of the fitted model.
        params: Fitted model parameters.
        fitted_values: Fitted retention values for observed periods.
        projected_values: Projected retention for future periods.
        r_squared: Goodness of fit.
    """

    model_type: str
    params: dict[str, float]
    fitted_values: np.ndarray
    projected_values: np.ndarray
    r_squared: float


@dataclass
class CohortComparisonResult:
    """Result of statistical cohort comparison.

    Attributes:
        period: Period number being compared.
        retention_a: Retention rate for cohort A.
        retention_b: Retention rate for cohort B.
        z_stat: Z-statistic from proportions test.
        p_value: P-value.
        is_significant: Whether p_value < 0.05.
    """

    period: int
    retention_a: float
    retention_b: float
    z_stat: float
    p_value: float
    is_significant: bool


class CohortAnalyzer:
    """Analyzes cohort retention for marketplace users.

    Args:
        min_cohort_size: Minimum cohort size to include in analysis.

    Example:
        >>> analyzer = CohortAnalyzer()
        >>> matrix = analyzer.build_cohort_matrix(orders_df)
    """

    def __init__(self, min_cohort_size: int = 50) -> None:
        self.min_cohort_size = min_cohort_size

    def build_cohort_matrix(
        self,
        orders_df: pd.DataFrame,
        period: str = "M",
    ) -> pd.DataFrame:
        """Build cohort retention matrix.

        Args:
            orders_df: DataFrame with columns [user_id, order_date].
            period: Pandas frequency string for cohort periods (default 'M').

        Returns:
            Pivot table: rows = cohort month, columns = period number (0, 1, ...),
            values = retention rate (fraction of cohort active in that period).
        """
        df = orders_df[["user_id", "order_date"]].copy()
        df["order_date"] = pd.to_datetime(df["order_date"])

        df["cohort"] = df.groupby("user_id")["order_date"].transform("min").dt.to_period(period)
        df["order_period"] = df["order_date"].dt.to_period(period)
        df["period_number"] = (df["order_period"] - df["cohort"]).apply(lambda x: x.n)

        cohort_sizes = (
            df[df["period_number"] == 0]
            .groupby("cohort")["user_id"]
            .nunique()
            .rename("cohort_size")
        )

        retention = (
            df.groupby(["cohort", "period_number"])["user_id"]
            .nunique()
            .reset_index()
            .rename(columns={"user_id": "active_users"})
        )
        retention = retention.merge(cohort_sizes, on="cohort")
        retention["retention_rate"] = retention["active_users"] / retention["cohort_size"]

        matrix = retention.pivot_table(
            index="cohort",
            columns="period_number",
            values="retention_rate",
        )

        valid_cohorts = cohort_sizes[cohort_sizes >= self.min_cohort_size].index
        matrix = matrix.loc[matrix.index.isin(valid_cohorts)]

        return matrix

    def retention_curve(
        self,
        cohort_matrix: pd.DataFrame,
        cohort: Optional[str] = None,
    ) -> pd.DataFrame:
        """Return retention curve for a cohort or average across all cohorts.

        Args:
            cohort_matrix: Output of build_cohort_matrix().
            cohort: Specific cohort label. If None, returns average with 95% CIs.

        Returns:
            DataFrame with columns: period, retention, ci_lower, ci_upper.
        """
        if cohort is not None:
            row = cohort_matrix.loc[cohort]
            return pd.DataFrame({
                "period": row.index,
                "retention": row.values,
                "ci_lower": row.values,
                "ci_upper": row.values,
            }).dropna()

        mean_ret = cohort_matrix.mean()
        std_ret = cohort_matrix.std()
        n = cohort_matrix.notna().sum()
        se = std_ret / np.sqrt(n)
        z = 1.96
        return pd.DataFrame({
            "period": mean_ret.index,
            "retention": mean_ret.values,
            "ci_lower": (mean_ret - z * se).values,
            "ci_upper": (mean_ret + z * se).values,
        }).dropna()

    def compare_cohorts(
        self,
        cohort_matrix: pd.DataFrame,
        cohort_a: str,
        cohort_b: str,
    ) -> list[CohortComparisonResult]:
        """Compare two cohorts at each period using proportions z-test.

        Args:
            cohort_matrix: Output of build_cohort_matrix().
            cohort_a: Label for cohort A.
            cohort_b: Label for cohort B.

        Returns:
            List of CohortComparisonResult for each common period.
        """
        row_a = cohort_matrix.loc[cohort_a].dropna()
        row_b = cohort_matrix.loc[cohort_b].dropna()
        common_periods = row_a.index.intersection(row_b.index)

        results = []
        for period in common_periods:
            p1 = float(row_a[period])
            p2 = float(row_b[period])

            p_pool = (p1 + p2) / 2
            se = np.sqrt(p_pool * (1 - p_pool) * (1 / 100 + 1 / 100))
            z_stat = (p1 - p2) / se if se > 0 else 0.0
            p_value = float(2 * (1 - stats.norm.cdf(abs(z_stat))))

            results.append(CohortComparisonResult(
                period=int(period),
                retention_a=round(p1, 4),
                retention_b=round(p2, 4),
                z_stat=round(z_stat, 4),
                p_value=round(p_value, 4),
                is_significant=bool(p_value < 0.05),
            ))
        return results

    def fit_retention_model(
        self,
        retention_curve_df: pd.DataFrame,
    ) -> RetentionModelResult:
        """Fit an exponential decay retention model and project to months 13-24.

        Model: retention(t) = a * exp(-b * t)

        Args:
            retention_curve_df: Output of retention_curve() with 'period'
                and 'retention' columns.

        Returns:
            RetentionModelResult with fitted params and projected values.
        """
        df = retention_curve_df.dropna()
        t = df["period"].values.astype(float)
        y = df["retention"].values.astype(float)

        def model(t: np.ndarray, a: float, b: float) -> np.ndarray:
            return a * np.exp(-b * t)

        try:
            popt, _ = optimize.curve_fit(
                model, t, y,
                p0=[1.0, 0.1],
                bounds=([0.0, 0.0], [2.0, 5.0]),
                maxfev=10000,
            )
            a, b = float(popt[0]), float(popt[1])
        except (RuntimeError, ValueError):
            valid = y > 0
            if valid.sum() >= 2:
                log_y = np.log(y[valid])
                coeffs = np.polyfit(t[valid], log_y, 1)
                b = float(-coeffs[0])
                a = float(np.exp(coeffs[1]))
            else:
                a, b = 1.0, 0.1

        fitted = model(t, a, b)
        ss_res = np.sum((y - fitted) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        r_squared = float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0

        future_t = np.arange(int(t.max()) + 1, int(t.max()) + 13)
        projected = model(future_t, a, b)

        return RetentionModelResult(
            model_type="exponential_decay",
            params={"a": round(a, 6), "b": round(b, 6)},
            fitted_values=np.round(fitted, 4),
            projected_values=np.round(np.clip(projected, 0, 1), 4),
            r_squared=round(r_squared, 4),
        )
