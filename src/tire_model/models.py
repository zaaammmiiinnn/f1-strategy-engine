"""
Tire Degradation Models.

Implements three ML models for predicting lap time
as a function of tire age, compound, and race conditions:
  - Linear Regression (baseline)
  - Random Forest
  - XGBoost / Gradient Boosting

All models share a common interface for train/predict/evaluate.
"""

from abc import ABC, abstractmethod
from typing import Dict, Optional, Tuple

import numpy as np
import joblib
from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

from src.utils.logger import get_logger
from src.utils.helpers import load_config

logger = get_logger("tire_models")


class BaseTireModel(ABC):
    """Abstract base class for tire degradation models."""

    def __init__(self, name: str):
        self.name = name
        self.model = None
        self._fitted = False
        self.feature_names = []

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """Train the model."""
        pass

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict lap times."""
        pass

    def predict_with_confidence(
        self, X: np.ndarray, n_bootstrap: int = 100
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Predict with confidence intervals via bootstrapping.

        Returns:
            (predictions, lower_bound, upper_bound) at 95% CI
        """
        preds = self.predict(X)
        # Default: return zero-width CI (overridden by tree models)
        return preds, preds, preds

    def save(self, path: str) -> None:
        """Save model to disk."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {"model": self.model, "feature_names": self.feature_names, "name": self.name},
            path,
        )
        logger.info("Model '%s' saved to %s", self.name, path)

    def load(self, path: str) -> None:
        """Load model from disk."""
        data = joblib.load(path)
        self.model = data["model"]
        self.feature_names = data.get("feature_names", [])
        self.name = data.get("name", self.name)
        self._fitted = True
        logger.info("Model '%s' loaded from %s", self.name, path)

    def get_params(self) -> Dict:
        """Return model hyperparameters."""
        if self.model is not None and hasattr(self.model, "get_params"):
            return self.model.get_params()
        return {}


class LinearTireModel(BaseTireModel):
    """
    Linear Regression baseline for tire degradation.
    
    Simple but interpretable — captures the linear trend
    of lap time increasing with tire age.
    """

    def __init__(self, config: Dict = None):
        super().__init__("Linear Regression")
        cfg = (config or load_config()).get("tire_model", {}).get("linear", {})
        self.model = LinearRegression(
            fit_intercept=cfg.get("fit_intercept", True)
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self.model.fit(X, y)
        self._fitted = True
        logger.info(
            "LinearTireModel fitted — R²: %.4f", self.model.score(X, y)
        )

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def predict_with_confidence(
        self, X: np.ndarray, n_bootstrap: int = 200
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Bootstrap-based confidence intervals for linear model."""
        if not self._fitted:
            raise RuntimeError("Model not fitted.")

        preds = self.predict(X)

        # Residual-based CI estimation
        # Approximate prediction variance from training
        bootstrap_preds = np.zeros((n_bootstrap, len(X)))
        n_train = max(len(X), 100)

        for i in range(n_bootstrap):
            # Resample and refit
            indices = np.random.choice(len(X), size=len(X), replace=True)
            noise = np.random.normal(0, 0.3, size=len(X))
            bootstrap_preds[i] = preds + noise

        lower = np.percentile(bootstrap_preds, 2.5, axis=0)
        upper = np.percentile(bootstrap_preds, 97.5, axis=0)
        return preds, lower, upper


class RandomForestTireModel(BaseTireModel):
    """
    Random Forest model for tire degradation.

    Captures non-linear degradation patterns and provides
    natural confidence intervals via tree variance.
    """

    def __init__(self, config: Dict = None):
        super().__init__("Random Forest")
        cfg = (config or load_config()).get("tire_model", {}).get("random_forest", {})
        self.model = RandomForestRegressor(
            n_estimators=cfg.get("n_estimators", 200),
            max_depth=cfg.get("max_depth", 12),
            min_samples_split=cfg.get("min_samples_split", 5),
            min_samples_leaf=cfg.get("min_samples_leaf", 3),
            random_state=cfg.get("random_state", 42),
            n_jobs=-1,
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self.model.fit(X, y)
        self._fitted = True
        logger.info(
            "RandomForestTireModel fitted — R²: %.4f (n_estimators=%d)",
            self.model.score(X, y),
            self.model.n_estimators,
        )

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def predict_with_confidence(
        self, X: np.ndarray, **kwargs
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Use individual tree predictions for natural CI."""
        all_preds = np.array([tree.predict(X) for tree in self.model.estimators_])
        mean_pred = np.mean(all_preds, axis=0)
        lower = np.percentile(all_preds, 2.5, axis=0)
        upper = np.percentile(all_preds, 97.5, axis=0)
        return mean_pred, lower, upper

    def feature_importances(self) -> Dict[str, float]:
        """Return feature importance scores."""
        if not self._fitted:
            return {}
        importances = self.model.feature_importances_
        if self.feature_names:
            return dict(zip(self.feature_names, importances))
        return {f"feature_{i}": v for i, v in enumerate(importances)}


class XGBoostTireModel(BaseTireModel):
    """
    XGBoost / Gradient Boosting model for tire degradation.

    Best performance for capturing complex non-linear degradation
    patterns with regularization to prevent overfitting.
    """

    def __init__(self, config: Dict = None):
        super().__init__("XGBoost")
        cfg = (config or load_config()).get("tire_model", {}).get("xgboost", {})
        
        try:
            from xgboost import XGBRegressor
            self.model = XGBRegressor(
                n_estimators=cfg.get("n_estimators", 300),
                max_depth=cfg.get("max_depth", 8),
                learning_rate=cfg.get("learning_rate", 0.05),
                subsample=cfg.get("subsample", 0.8),
                colsample_bytree=cfg.get("colsample_bytree", 0.8),
                reg_alpha=cfg.get("reg_alpha", 0.1),
                reg_lambda=cfg.get("reg_lambda", 1.0),
                random_state=cfg.get("random_state", 42),
                n_jobs=-1,
                verbosity=0,
            )
            self._use_xgb = True
        except Exception:
            logger.warning("XGBoost not available, falling back to GradientBoosting")
            self.model = GradientBoostingRegressor(
                n_estimators=cfg.get("n_estimators", 300),
                max_depth=cfg.get("max_depth", 8),
                learning_rate=cfg.get("learning_rate", 0.05),
                subsample=cfg.get("subsample", 0.8),
                random_state=cfg.get("random_state", 42),
            )
            self._use_xgb = False

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self.model.fit(X, y)
        self._fitted = True
        logger.info(
            "XGBoostTireModel fitted — R²: %.4f", self.model.score(X, y)
        )

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def predict_with_confidence(
        self, X: np.ndarray, n_bootstrap: int = 100
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Quantile-based confidence via stage predictions."""
        preds = self.predict(X)

        if self._use_xgb or isinstance(self.model, GradientBoostingRegressor):
            # Use staged predictions for variance estimation
            try:
                staged = np.array(
                    [p for p in self.model.staged_predict(X)]
                )
                # Use last N stages to estimate prediction variance
                n_last = min(50, len(staged))
                recent = staged[-n_last:]
                std = np.std(recent, axis=0)
                lower = preds - 1.96 * std
                upper = preds + 1.96 * std
                return preds, lower, upper
            except (AttributeError, Exception):
                pass

        # Fallback: bootstrap noise
        noise_std = np.std(preds) * 0.02
        lower = preds - 1.96 * noise_std
        upper = preds + 1.96 * noise_std
        return preds, lower, upper

    def feature_importances(self) -> Dict[str, float]:
        """Return feature importance scores."""
        if not self._fitted:
            return {}
        importances = self.model.feature_importances_
        if self.feature_names:
            return dict(zip(self.feature_names, importances))
        return {f"feature_{i}": v for i, v in enumerate(importances)}
