"""Customer Lifetime Value estimation using BG/NBD and Gamma-Gamma models.

Uses the `lifetimes` library to fit probabilistic models:
- BG/NBD: Predicts future purchase frequency and probability alive
- Gamma-Gamma: Predicts expected monetary value per transaction
Combined: Estimates 12-month LTV with time-value discounting.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas as pd

try:
    from lifetimes import BetaGeoFitter, GammaGammaFitter
    from lifetimes.utils import summary_data_from_transaction_dataframe

    LIFETIMES_AVAILABLE = True
except ImportError:
    LIFETIMES_AVAILABLE = False


class LTVEstimator:
    """Estimates customer lifetime value using probabilistic models.

    Implements the BG/NBD model for transaction frequency prediction
    and the Gamma-Gamma model for monetary value estimation.

    Args:
        penalizer_coef: L2 regularization for model fitting.

    Example:
        >>> estimator = LTVEstimator()
        >>> bgnbd, summary_df = estimator.fit_bgnbd(orders_df)
        >>> gg_model = estimator.fit_gamma_gamma(orders_df, bgnbd)
        >>> ltv_df = estimator.estimate_ltv(bgnbd, gg_model)
    """

    def __init__(self, penalizer_coef: float = 0.01) -> None:
        self.penalizer_coef = penalizer_coef
        self._summary_df: Optional[pd.DataFrame] = None

    def _prepare_summary(self, orders_df: pd.DataFrame) -> pd.DataFrame:
        """Convert transaction log to RFM summary for lifetimes models."""
        if not LIFETIMES_AVAILABLE:
            return self._manual_summary(orders_df)

        df = orders_df[["user_id", "order_date", "total"]].copy()
        df["order_date"] = pd.to_datetime(df["order_date"])
        observation_period_end = df["order_date"].max()

        try:
            summary = summary_data_from_transaction_dataframe(
                df,
                customer_id_col="user_id",
                datetime_col="order_date",
                monetary_value_col="total",
                observation_period_end=observation_period_end,
                freq="D",
            )
        except Exception:
            summary = self._manual_summary(orders_df)

        return summary

    def _manual_summary(self, orders_df: pd.DataFrame) -> pd.DataFrame:
        """Fallback RFM summary without lifetimes library."""
        df = orders_df.copy()
        df["order_date"] = pd.to_datetime(df["order_date"])
        observation_end = df["order_date"].max()

        summary = df.groupby("user_id").agg(
            frequency=("order_date", lambda x: max(0, len(x) - 1)),
            recency=("order_date", lambda x: (x.max() - x.min()).days),
            T=("order_date", lambda x: (observation_end - x.min()).days),
            monetary_value=("total", "mean"),
        ).reset_index()

        summary = summary[summary["frequency"] > 0].copy()
        return summary.set_index("user_id")

    def fit_bgnbd(
        self,
        orders_df: pd.DataFrame,
    ) -> tuple[Any, pd.DataFrame]:
        """Fit BG/NBD model for purchase frequency and probability alive.

        Args:
            orders_df: DataFrame with [user_id, order_date, total].

        Returns:
            Tuple of (fitted_model, summary_df) where summary_df contains
            user_id, predicted_purchases_30d, predicted_purchases_90d,
            predicted_purchases_365d, probability_alive.
        """
        summary = self._prepare_summary(orders_df)
        self._summary_df = summary

        if not LIFETIMES_AVAILABLE:
            return self._fallback_bgnbd(summary)

        model = BetaGeoFitter(penalizer_coef=self.penalizer_coef)
        try:
            model.fit(
                summary["frequency"],
                summary["recency"],
                summary["T"],
                verbose=False,
            )
        except Exception:
            return self._fallback_bgnbd(summary)

        idx = summary.reset_index()
        user_col = "user_id" if "user_id" in idx.columns else idx.columns[0]
        result = idx[[user_col]].rename(columns={user_col: "user_id"})

        for days, col in [
            (30, "predicted_purchases_30d"),
            (90, "predicted_purchases_90d"),
            (365, "predicted_purchases_365d"),
        ]:
            result[col] = model.conditional_expected_number_of_purchases_up_to_time(
                days, summary["frequency"], summary["recency"], summary["T"],
            ).values

        result["probability_alive"] = model.conditional_probability_alive(
            summary["frequency"], summary["recency"], summary["T"],
        ).values

        return model, result

    def _fallback_bgnbd(self, summary: pd.DataFrame) -> tuple[None, pd.DataFrame]:
        """Fallback when lifetimes is unavailable."""
        idx = summary.reset_index()
        user_col = "user_id" if "user_id" in idx.columns else idx.columns[0]
        result = idx[[user_col]].rename(columns={user_col: "user_id"})

        freq = summary["frequency"].values
        T = summary["T"].values
        daily_rate = np.where(T > 0, (freq + 1) / T, 0.001)

        result["predicted_purchases_30d"] = daily_rate * 30
        result["predicted_purchases_90d"] = daily_rate * 90
        result["predicted_purchases_365d"] = daily_rate * 365
        result["probability_alive"] = np.clip(
            0.9 - (summary["recency"].values / (T + 1)) * 0.5, 0.1, 0.99
        )

        return None, result

    def fit_gamma_gamma(
        self,
        orders_df: pd.DataFrame,
        bgnbd_model: Any,
    ) -> Any:
        """Fit Gamma-Gamma model for monetary value estimation.

        Args:
            orders_df: DataFrame with [user_id, order_date, total].
            bgnbd_model: Fitted BG/NBD model.

        Returns:
            Fitted GammaGammaFitter model or None if unavailable.
        """
        if not LIFETIMES_AVAILABLE or bgnbd_model is None:
            return None

        summary = self._summary_df
        if summary is None:
            summary = self._prepare_summary(orders_df)

        repeat_buyers = summary[
            (summary["frequency"] > 0) & (summary["monetary_value"] > 0)
        ]

        model = GammaGammaFitter(penalizer_coef=self.penalizer_coef)
        try:
            model.fit(repeat_buyers["frequency"], repeat_buyers["monetary_value"], verbose=False)
            return model
        except Exception:
            return None

    def estimate_ltv(
        self,
        bgnbd_model: Any,
        gg_model: Any,
        months: int = 12,
        discount_rate: float = 0.01,
    ) -> pd.DataFrame:
        """Estimate 12-month customer lifetime value.

        Args:
            bgnbd_model: Fitted BG/NBD model.
            gg_model: Fitted Gamma-Gamma model.
            months: Forecast horizon in months.
            discount_rate: Monthly discount rate for NPV calculation.

        Returns:
            DataFrame with user_id, predicted_ltv_12m, and segment
            (low/medium/high/whale based on quartiles).
        """
        if self._summary_df is None:
            raise RuntimeError("Call fit_bgnbd() before estimate_ltv().")

        summary = self._summary_df

        if LIFETIMES_AVAILABLE and bgnbd_model is not None and gg_model is not None:
            try:
                repeat_buyers = summary[
                    (summary["frequency"] > 0) & (summary["monetary_value"] > 0)
                ]
                ltv_values = gg_model.customer_lifetime_value(
                    bgnbd_model,
                    repeat_buyers["frequency"],
                    repeat_buyers["recency"],
                    repeat_buyers["T"],
                    repeat_buyers["monetary_value"],
                    time=months,
                    discount_rate=discount_rate,
                    freq="D",
                )
                idx = repeat_buyers.reset_index()
                user_col = "user_id" if "user_id" in idx.columns else idx.columns[0]
                result = pd.DataFrame({
                    "user_id": idx[user_col].values,
                    "predicted_ltv_12m": ltv_values.values,
                })
            except Exception:
                result = self._heuristic_ltv(summary, months, discount_rate)
        else:
            result = self._heuristic_ltv(summary, months, discount_rate)

        q25, q50, q75 = result["predicted_ltv_12m"].quantile([0.25, 0.50, 0.75])
        result["segment"] = pd.cut(
            result["predicted_ltv_12m"],
            bins=[-np.inf, q25, q50, q75, np.inf],
            labels=["low", "medium", "high", "whale"],
        )
        return result

    def _heuristic_ltv(
        self,
        summary: pd.DataFrame,
        months: int,
        discount_rate: float,
    ) -> pd.DataFrame:
        """Simple heuristic LTV when lifetimes models are unavailable."""
        idx = summary.reset_index()
        user_col = "user_id" if "user_id" in idx.columns else idx.columns[0]

        freq = summary["frequency"].values
        T = summary["T"].values
        monetary = summary.get("monetary_value", pd.Series(25.0, index=summary.index)).values

        daily_rate = np.where(T > 0, (freq + 1) / T, 0.001)
        monthly_rate = daily_rate * 30
        discount_factors = np.array([1 / (1 + discount_rate) ** m for m in range(1, months + 1)])
        ltv = monetary * monthly_rate * discount_factors.sum()

        return pd.DataFrame({
            "user_id": idx[user_col].values,
            "predicted_ltv_12m": ltv,
        })

    def ltv_by_segment(
        self,
        ltv_df: pd.DataFrame,
        segment_col: str,
    ) -> pd.DataFrame:
        """Aggregate LTV statistics by a segment column.

        Args:
            ltv_df: DataFrame with user_id and predicted_ltv_12m, merged
                with a segment column.
            segment_col: Column to group by (e.g. 'signup_channel', 'city',
                'rfm_segment', 'cluster').

        Returns:
            DataFrame with segment stats: count, total_ltv, avg_ltv,
            median_ltv, p75_ltv, p90_ltv.
        """
        if segment_col not in ltv_df.columns:
            raise ValueError(f"Column '{segment_col}' not found in ltv_df.")

        summary = (
            ltv_df.groupby(segment_col)["predicted_ltv_12m"]
            .agg(
                count="count",
                total_ltv="sum",
                avg_ltv="mean",
                median_ltv="median",
                p75_ltv=lambda x: x.quantile(0.75),
                p90_ltv=lambda x: x.quantile(0.90),
            )
            .reset_index()
        )
        for col in ["total_ltv", "avg_ltv", "median_ltv", "p75_ltv", "p90_ltv"]:
            summary[col] = summary[col].round(2)
        return summary.sort_values("avg_ltv", ascending=False).reset_index(drop=True)
