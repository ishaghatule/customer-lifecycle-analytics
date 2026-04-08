"""Churn prediction module: feature engineering and modeling."""

from lifecycle.churn.features import build_churn_features
from lifecycle.churn.model import ChurnPredictor

__all__ = ["build_churn_features", "ChurnPredictor"]
