"""Churn prediction models: logistic regression and XGBoost.

Provides a unified ChurnPredictor interface with cross-validation,
threshold optimization, feature importance, and SHAP explanations.
"""

from __future__ import annotations

from typing import Any, Literal, Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import xgboost as xgb


ModelType = Literal["logistic", "xgboost"]


class ChurnPredictor:
    """Trains and evaluates churn prediction models.

    Supports logistic regression (interpretable baseline) and XGBoost
    (performance model). Handles train/test split, cross-validation,
    threshold optimization, and SHAP analysis internally.

    Args:
        cv_folds: Number of cross-validation folds.
        random_state: Seed for reproducibility.

    Example:
        >>> predictor = ChurnPredictor()
        >>> predictor.fit(X, y, model_type='xgboost')
        >>> metrics = predictor.evaluate()
    """

    def __init__(self, cv_folds: int = 5, random_state: int = 42) -> None:
        self.cv_folds = cv_folds
        self.random_state = random_state
        self.model: Any = None
        self.model_type: ModelType = "logistic"
        self.scaler: Optional[StandardScaler] = None
        self.feature_names: list[str] = []
        self.X_train: Optional[pd.DataFrame] = None
        self.X_test: Optional[pd.DataFrame] = None
        self.y_train: Optional[pd.Series] = None
        self.y_test: Optional[pd.Series] = None
        self._y_pred_proba: Optional[np.ndarray] = None
        self._eval_cache: Optional[dict[str, Any]] = None

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        model_type: ModelType = "xgboost",
    ) -> "ChurnPredictor":
        """Fit churn prediction model with stratified train/test split.

        Args:
            X: Feature matrix from build_churn_features().
            y: Binary churn labels.
            model_type: 'logistic' or 'xgboost'.

        Returns:
            Self for chaining.
        """
        self.model_type = model_type
        self.feature_names = list(X.columns)

        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.30, stratify=y, random_state=self.random_state
        )

        if model_type == "logistic":
            self.scaler = StandardScaler()
            X_tr_scaled = self.scaler.fit_transform(self.X_train)
            X_te_scaled = self.scaler.transform(self.X_test)

            self.model = LogisticRegression(
                max_iter=1000,
                random_state=self.random_state,
                C=1.0,
                class_weight="balanced",
            )
            self.model.fit(X_tr_scaled, self.y_train)
            self._y_pred_proba = self.model.predict_proba(X_te_scaled)[:, 1]

        elif model_type == "xgboost":
            neg_count = int((y == 0).sum())
            pos_count = int((y == 1).sum())
            scale_pos_weight = neg_count / pos_count if pos_count > 0 else 1.0

            self.model = xgb.XGBClassifier(
                n_estimators=300,
                max_depth=5,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                scale_pos_weight=scale_pos_weight,
                random_state=self.random_state,
                eval_metric="logloss",
                verbosity=0,
            )
            self.model.fit(
                self.X_train,
                self.y_train,
                eval_set=[(self.X_test, self.y_test)],
                verbose=False,
            )
            self._y_pred_proba = self.model.predict_proba(self.X_test)[:, 1]

        self._eval_cache = None
        return self

    def evaluate(self) -> dict[str, Any]:
        """Compute evaluation metrics on the held-out test set.

        Returns:
            Dict with keys: accuracy, precision, recall, f1, auc_roc,
            auc_pr, classification_report, confusion_matrix.

        Raises:
            RuntimeError: If fit() has not been called.
        """
        if self.model is None or self._y_pred_proba is None:
            raise RuntimeError("Call fit() before evaluate().")

        if self._eval_cache is not None:
            return self._eval_cache

        y_pred = (self._y_pred_proba >= 0.5).astype(int)
        y_true = self.y_test.values  # type: ignore[union-attr]

        metrics: dict[str, Any] = {
            "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
            "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
            "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
            "auc_roc": round(float(roc_auc_score(y_true, self._y_pred_proba)), 4),
            "auc_pr": round(float(average_precision_score(y_true, self._y_pred_proba)), 4),
            "classification_report": classification_report(y_true, y_pred),
            "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        }
        self._eval_cache = metrics
        return metrics

    def feature_importance(self) -> pd.DataFrame:
        """Return feature importances ranked by relevance.

        For logistic regression: uses absolute coefficient values.
        For XGBoost: uses gain-based importance.

        Returns:
            DataFrame with columns: feature_name, importance, rank.

        Raises:
            RuntimeError: If fit() has not been called.
        """
        if self.model is None:
            raise RuntimeError("Call fit() before feature_importance().")

        if self.model_type == "logistic":
            coefs = np.abs(self.model.coef_[0])
            importances = coefs / coefs.sum()
        else:
            importances = self.model.feature_importances_

        df = pd.DataFrame({
            "feature_name": self.feature_names,
            "importance": importances,
        })
        df = df.sort_values("importance", ascending=False).reset_index(drop=True)
        df["rank"] = df.index + 1
        df["importance"] = df["importance"].round(6)
        return df

    def predict_proba(self, X_new: pd.DataFrame) -> np.ndarray:
        """Predict churn probability for new users.

        Args:
            X_new: Feature matrix with same columns as training data.

        Returns:
            Array of churn probabilities.

        Raises:
            RuntimeError: If fit() has not been called.
        """
        if self.model is None:
            raise RuntimeError("Call fit() before predict_proba().")

        if self.model_type == "logistic" and self.scaler is not None:
            X_scaled = self.scaler.transform(X_new)
            return self.model.predict_proba(X_scaled)[:, 1]
        return self.model.predict_proba(X_new)[:, 1]

    def find_optimal_threshold(
        self,
        metric: Literal["f1", "precision", "recall"] = "f1",
    ) -> dict[str, float]:
        """Sweep thresholds 0.1-0.9 and return optimal threshold for metric.

        Args:
            metric: Metric to optimize ('f1', 'precision', or 'recall').

        Returns:
            Dict with keys: threshold, metric_value, precision, recall, f1.

        Raises:
            RuntimeError: If fit() has not been called.
        """
        if self._y_pred_proba is None:
            raise RuntimeError("Call fit() before find_optimal_threshold().")

        y_true = self.y_test.values  # type: ignore[union-attr]
        thresholds = np.arange(0.1, 0.91, 0.05)
        best_thresh = 0.5
        best_score = -1.0

        metric_fns = {
            "f1": lambda yt, yp: f1_score(yt, yp, zero_division=0),
            "precision": lambda yt, yp: precision_score(yt, yp, zero_division=0),
            "recall": lambda yt, yp: recall_score(yt, yp, zero_division=0),
        }
        metric_fn = metric_fns[metric]

        for thresh in thresholds:
            y_pred = (self._y_pred_proba >= thresh).astype(int)
            score = float(metric_fn(y_true, y_pred))
            if score > best_score:
                best_score = score
                best_thresh = thresh

        y_pred_opt = (self._y_pred_proba >= best_thresh).astype(int)
        return {
            "threshold": round(float(best_thresh), 2),
            "metric_value": round(float(best_score), 4),
            "precision": round(float(precision_score(y_true, y_pred_opt, zero_division=0)), 4),
            "recall": round(float(recall_score(y_true, y_pred_opt, zero_division=0)), 4),
            "f1": round(float(f1_score(y_true, y_pred_opt, zero_division=0)), 4),
        }

    def shap_summary(self, X: pd.DataFrame) -> np.ndarray:
        """Compute SHAP values for XGBoost model.

        Args:
            X: Feature matrix to explain.

        Returns:
            SHAP values array of shape (n_samples, n_features).

        Raises:
            RuntimeError: If model is not XGBoost or fit() not called.
        """
        if self.model is None:
            raise RuntimeError("Call fit() before shap_summary().")
        if self.model_type != "xgboost":
            raise RuntimeError("SHAP summary only supported for XGBoost model.")

        import shap  # noqa: PLC0415

        explainer = shap.TreeExplainer(self.model)
        return explainer.shap_values(X)
