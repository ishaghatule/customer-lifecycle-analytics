"""Behavioral clustering for marketplace users.

Uses K-Means with StandardScaler on engineered user-level features
to identify behavioral archetypes beyond RFM scoring.
"""

from __future__ import annotations

import warnings
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class BehavioralSegmenter:
    """Clusters users based on behavioral features.

    Combines order patterns, timing preferences, and engagement signals
    into a user-level feature matrix, then applies K-Means clustering.

    Args:
        random_state: Random seed for reproducibility.

    Example:
        >>> segmenter = BehavioralSegmenter()
        >>> features = segmenter.prepare_features(orders_df)
        >>> k_scores = segmenter.find_optimal_k(features)
        >>> labels = segmenter.fit(features, k=4)
        >>> profile = segmenter.profile_clusters(features, labels)
    """

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state
        self.pipeline: Optional[Pipeline] = None
        self.feature_cols: list[str] = []

    def prepare_features(
        self,
        orders_df: pd.DataFrame,
        events_df: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """Build user-level feature matrix for clustering.

        Args:
            orders_df: DataFrame with columns [user_id, order_date, total,
                delivery_time_minutes, rating, restaurant_id].
            events_df: Optional events DataFrame (reserved for future use).

        Returns:
            DataFrame indexed by user_id with behavioral features.
        """
        df = orders_df.copy()
        df["order_date"] = pd.to_datetime(df["order_date"])
        snapshot = df["order_date"].max()

        features = df.groupby("user_id").agg(
            recency=("order_date", lambda x: (snapshot - x.max()).days),
            frequency=("order_date", "count"),
            monetary=("total", "mean"),
            avg_delivery_time=("delivery_time_minutes", "mean"),
            avg_rating_given=("rating", "mean"),
            distinct_restaurants=("restaurant_id", "nunique"),
            first_order=("order_date", "min"),
        ).reset_index()

        features["days_since_signup"] = (snapshot - features["first_order"]).dt.days
        features["orders_per_month"] = (
            features["frequency"] / (features["days_since_signup"] / 30 + 1)
        )

        # Pct reorders at same restaurant
        rest_counts = df.groupby(["user_id", "restaurant_id"]).size().reset_index(name="cnt")
        total_orders = df.groupby("user_id").size().reset_index(name="total")
        max_restaurant = rest_counts.groupby("user_id")["cnt"].max().reset_index(name="max_cnt")
        reorder_df = total_orders.merge(max_restaurant, on="user_id")
        reorder_df["pct_reorders_same_restaurant"] = reorder_df["max_cnt"] / reorder_df["total"]
        features = features.merge(
            reorder_df[["user_id", "pct_reorders_same_restaurant"]], on="user_id", how="left"
        )

        df["hour"] = df["order_date"].dt.hour
        df["is_weekend"] = df["order_date"].dt.dayofweek >= 5
        df["is_dinner"] = df["hour"].between(17, 21)

        pct_weekend = (
            df.groupby("user_id")["is_weekend"].mean().reset_index()
            .rename(columns={"is_weekend": "pct_weekend_orders"})
        )
        pct_dinner = (
            df.groupby("user_id")["is_dinner"].mean().reset_index()
            .rename(columns={"is_dinner": "pct_dinner_orders"})
        )

        features = features.merge(pct_weekend, on="user_id", how="left")
        features = features.merge(pct_dinner, on="user_id", how="left")

        feature_cols = [
            "recency", "frequency", "monetary", "avg_delivery_time",
            "avg_rating_given", "distinct_restaurants", "orders_per_month",
            "pct_reorders_same_restaurant", "pct_weekend_orders", "pct_dinner_orders",
        ]
        self.feature_cols = feature_cols

        return features.set_index("user_id")[feature_cols].fillna(0)

    def find_optimal_k(
        self,
        feature_matrix: pd.DataFrame,
        k_range: tuple[int, int] = (2, 10),
    ) -> dict[str, dict[int, float]]:
        """Find optimal number of clusters using silhouette and inertia.

        Args:
            feature_matrix: User-level feature matrix from prepare_features().
            k_range: Tuple of (min_k, max_k) to evaluate.

        Returns:
            Dict with keys 'silhouette' and 'inertia', each mapping k -> score.
        """
        scaler = StandardScaler()
        X = scaler.fit_transform(feature_matrix)

        silhouette_scores: dict[int, float] = {}
        inertia_scores: dict[int, float] = {}

        min_k, max_k = k_range
        for k in range(min_k, max_k + 1):
            km = KMeans(n_clusters=k, random_state=self.random_state, n_init=10)
            labels = km.fit_predict(X)
            inertia_scores[k] = float(km.inertia_)
            if k > 1:
                n_sample = min(10000, len(X))
                idx = np.random.default_rng(self.random_state).choice(len(X), n_sample, replace=False)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    sil = silhouette_score(X[idx], labels[idx])
                silhouette_scores[k] = float(sil)

        return {"silhouette": silhouette_scores, "inertia": inertia_scores}

    def fit(self, feature_matrix: pd.DataFrame, k: int) -> np.ndarray:
        """Fit K-Means clustering pipeline and return cluster labels.

        Args:
            feature_matrix: User-level feature matrix from prepare_features().
            k: Number of clusters.

        Returns:
            Array of integer cluster labels aligned with feature_matrix rows.
        """
        self.pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("kmeans", KMeans(n_clusters=k, random_state=self.random_state, n_init=10)),
        ])
        return self.pipeline.fit_predict(feature_matrix)

    def profile_clusters(
        self,
        feature_matrix: pd.DataFrame,
        labels: np.ndarray,
    ) -> pd.DataFrame:
        """Profile each cluster by mean feature values and size.

        Args:
            feature_matrix: User-level feature matrix.
            labels: Cluster labels from fit().

        Returns:
            DataFrame with cluster means, size, pct_of_users, and
            top_differentiators column.
        """
        df = feature_matrix.copy()
        df["cluster"] = labels

        profile = df.groupby("cluster").mean()
        profile["size"] = df.groupby("cluster").size()
        profile["pct_of_users"] = (profile["size"] / len(df) * 100).round(2)

        cluster_means = df.groupby("cluster")[feature_matrix.columns].mean()
        within_var = df.groupby("cluster")[feature_matrix.columns].var().mean()
        between_var = cluster_means.var()
        ratio = between_var / (within_var + 1e-10)
        top_features = ratio.nlargest(3).index.tolist()
        profile["top_differentiators"] = ", ".join(top_features)

        return profile.reset_index()
