"""RFM (Recency, Frequency, Monetary) segmentation.

Scores users on quintile-based R, F, M dimensions and assigns
human-readable segment labels for targeted marketing campaigns.
"""

from __future__ import annotations

from typing import Optional

import pandas as pd


SEGMENT_RULES: list[dict] = [
    {"label": "Champions",          "r_min": 4, "r_max": 5, "f_min": 4, "f_max": 5},
    {"label": "Loyal",              "r_min": 3, "r_max": 5, "f_min": 4, "f_max": 5},
    {"label": "Potential Loyalist", "r_min": 3, "r_max": 5, "f_min": 2, "f_max": 3},
    {"label": "New Customers",      "r_min": 4, "r_max": 5, "f_min": 1, "f_max": 1},
    {"label": "Promising",          "r_min": 3, "r_max": 4, "f_min": 1, "f_max": 1},
    {"label": "Need Attention",     "r_min": 3, "r_max": 3, "f_min": 3, "f_max": 3},
    {"label": "About to Sleep",     "r_min": 2, "r_max": 3, "f_min": 1, "f_max": 2},
    {"label": "At Risk",            "r_min": 1, "r_max": 2, "f_min": 3, "f_max": 5},
    {"label": "Can't Lose Them",    "r_min": 1, "r_max": 1, "f_min": 4, "f_max": 5},
    {"label": "Hibernating",        "r_min": 1, "r_max": 2, "f_min": 1, "f_max": 2},
    {"label": "Lost",               "r_min": 1, "r_max": 1, "f_min": 1, "f_max": 2},
]


class RFMSegmenter:
    """Segments users using Recency-Frequency-Monetary scoring.

    Scoring uses quintile-based binning:
    - Recency: inverse scoring (lower days = higher score)
    - Frequency: higher order count = higher score
    - Monetary: higher avg spend = higher score

    Args:
        n_quintiles: Number of scoring bins (default 5).

    Example:
        >>> segmenter = RFMSegmenter()
        >>> rfm_df = segmenter.compute_rfm(orders_df)
        >>> summary = segmenter.segment_summary(rfm_df)
    """

    def __init__(self, n_quintiles: int = 5) -> None:
        self.n_quintiles = n_quintiles

    def compute_rfm(
        self,
        orders_df: pd.DataFrame,
        snapshot_date: Optional[pd.Timestamp] = None,
    ) -> pd.DataFrame:
        """Compute RFM metrics and segment labels for all users.

        Args:
            orders_df: DataFrame with columns [user_id, order_date, total].
            snapshot_date: Reference date for recency calculation.
                Defaults to max order_date + 1 day.

        Returns:
            DataFrame with columns: user_id, recency_days, frequency,
            monetary_avg, monetary_total, R_score, F_score, M_score,
            rfm_score, rfm_segment.
        """
        df = orders_df[["user_id", "order_date", "total"]].copy()
        df["order_date"] = pd.to_datetime(df["order_date"])

        if snapshot_date is None:
            snapshot_date = df["order_date"].max() + pd.Timedelta(days=1)

        rfm = df.groupby("user_id").agg(
            recency_days=("order_date", lambda x: (snapshot_date - x.max()).days),
            frequency=("order_date", "count"),
            monetary_avg=("total", "mean"),
            monetary_total=("total", "sum"),
        ).reset_index()

        labels = list(range(1, self.n_quintiles + 1))

        rfm["R_score"] = pd.qcut(
            rfm["recency_days"], q=self.n_quintiles, labels=labels[::-1], duplicates="drop"
        ).astype(int)

        rfm["F_score"] = pd.qcut(
            rfm["frequency"], q=self.n_quintiles, labels=labels, duplicates="drop"
        ).astype(int)

        rfm["M_score"] = pd.qcut(
            rfm["monetary_avg"], q=self.n_quintiles, labels=labels, duplicates="drop"
        ).astype(int)

        rfm["rfm_score"] = (
            rfm["R_score"].astype(str)
            + rfm["F_score"].astype(str)
            + rfm["M_score"].astype(str)
        )

        rfm["rfm_segment"] = rfm.apply(
            lambda row: self._assign_segment(int(row["R_score"]), int(row["F_score"])),
            axis=1,
        )

        return rfm[[
            "user_id", "recency_days", "frequency", "monetary_avg", "monetary_total",
            "R_score", "F_score", "M_score", "rfm_score", "rfm_segment",
        ]]

    def _assign_segment(self, r: int, f: int) -> str:
        """Assign segment label based on R and F scores."""
        for rule in SEGMENT_RULES:
            if (rule["r_min"] <= r <= rule["r_max"] and rule["f_min"] <= f <= rule["f_max"]):
                return rule["label"]
        return "Other"

    def segment_summary(self, rfm_df: pd.DataFrame) -> pd.DataFrame:
        """Aggregate RFM statistics per segment.

        Args:
            rfm_df: Output of compute_rfm().

        Returns:
            DataFrame with columns: rfm_segment, count, pct_of_users,
            avg_recency, avg_frequency, avg_monetary, total_revenue.
        """
        total_users = len(rfm_df)
        summary = (
            rfm_df.groupby("rfm_segment")
            .agg(
                count=("user_id", "count"),
                avg_recency=("recency_days", "mean"),
                avg_frequency=("frequency", "mean"),
                avg_monetary=("monetary_avg", "mean"),
                total_revenue=("monetary_total", "sum"),
            )
            .reset_index()
        )
        summary["pct_of_users"] = (summary["count"] / total_users * 100).round(2)
        summary = summary.sort_values("total_revenue", ascending=False).reset_index(drop=True)

        for col in ["avg_recency", "avg_frequency", "avg_monetary"]:
            summary[col] = summary[col].round(2)
        summary["total_revenue"] = summary["total_revenue"].round(2)

        return summary
