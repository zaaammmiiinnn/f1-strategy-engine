"""
Model Evaluation and Comparison System.

Provides cross-validated evaluation, model comparison,
and visualization of tire degradation model performance.
"""

from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score, KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from src.tire_model.models import BaseTireModel, LinearTireModel, RandomForestTireModel, XGBoostTireModel
from src.tire_model.features import TireFeatureEngineer
from src.utils.logger import get_logger
from src.utils.helpers import load_config

logger = get_logger("evaluator")


class ModelEvaluator:
    """
    Trains, evaluates, and compares multiple tire degradation models.
    
    Provides:
    - Cross-validated metrics (RMSE, MAE, R²)
    - Side-by-side model comparison
    - Feature importance analysis
    - Best model selection
    """

    def __init__(self, config: Dict = None):
        self.config = config or load_config()
        self._tm_config = self.config.get("tire_model", {})
        self.cv_folds = self._tm_config.get("cv_folds", 5)
        self.test_size = self._tm_config.get("test_size", 0.2)
        self.random_state = self._tm_config.get("random_state", 42)

        self.feature_engineer = TireFeatureEngineer()
        self.models: Dict[str, BaseTireModel] = {}
        self.results: Dict[str, Dict] = {}
        self.best_model_name: Optional[str] = None

    def register_models(self, models: Dict[str, BaseTireModel] = None) -> None:
        """
        Register models for evaluation.
        
        If no models provided, creates default set.
        """
        if models:
            self.models = models
        else:
            self.models = {
                "Linear Regression": LinearTireModel(self.config),
                "Random Forest": RandomForestTireModel(self.config),
                "XGBoost": XGBoostTireModel(self.config),
            }
        logger.info("Registered %d models for evaluation", len(self.models))

    def evaluate_all(
        self,
        df: pd.DataFrame,
        target_col: str = "LapTimeSec",
    ) -> pd.DataFrame:
        """
        Train and evaluate all registered models.

        Args:
            df: Preprocessed DataFrame with features
            target_col: Target column name

        Returns:
            DataFrame with comparison metrics
        """
        X, y, feature_names = self.feature_engineer.transform(df, target_col)

        if len(X) == 0:
            raise ValueError("No valid training data after feature transformation.")

        # Train/test split
        np.random.seed(self.random_state)
        n = len(X)
        indices = np.random.permutation(n)
        split = int(n * (1 - self.test_size))
        train_idx, test_idx = indices[:split], indices[split:]

        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        logger.info(
            "Train/test split: %d/%d samples (%d features)",
            len(X_train), len(X_test), X.shape[1],
        )

        for name, model in self.models.items():
            logger.info("Training model: %s", name)
            model.feature_names = feature_names

            # Fit
            model.fit(X_train, y_train)

            # Predict
            y_train_pred = model.predict(X_train)
            y_test_pred = model.predict(X_test)

            # Cross-validation
            kf = KFold(n_splits=self.cv_folds, shuffle=True, random_state=self.random_state)
            cv_scores = []
            for fold_train, fold_val in kf.split(X_train):
                fold_model = self._clone_model(name)
                fold_model.fit(X_train[fold_train], y_train[fold_train])
                fold_pred = fold_model.predict(X_train[fold_val])
                cv_scores.append(
                    r2_score(y_train[fold_val], fold_pred)
                )

            # Compute metrics
            self.results[name] = {
                "train_rmse": np.sqrt(mean_squared_error(y_train, y_train_pred)),
                "test_rmse": np.sqrt(mean_squared_error(y_test, y_test_pred)),
                "train_mae": mean_absolute_error(y_train, y_train_pred),
                "test_mae": mean_absolute_error(y_test, y_test_pred),
                "train_r2": r2_score(y_train, y_train_pred),
                "test_r2": r2_score(y_test, y_test_pred),
                "cv_r2_mean": np.mean(cv_scores),
                "cv_r2_std": np.std(cv_scores),
            }

            logger.info(
                "%s — Test RMSE: %.4f, Test R²: %.4f, CV R²: %.4f±%.4f",
                name,
                self.results[name]["test_rmse"],
                self.results[name]["test_r2"],
                self.results[name]["cv_r2_mean"],
                self.results[name]["cv_r2_std"],
            )

        # Select best model
        self.best_model_name = min(
            self.results, key=lambda k: self.results[k]["test_rmse"]
        )
        logger.info("Best model: %s", self.best_model_name)

        # Build comparison DataFrame
        return pd.DataFrame(self.results).T.round(4)

    def _clone_model(self, name: str) -> BaseTireModel:
        """Create a fresh copy of a model by name."""
        if "Linear" in name:
            return LinearTireModel(self.config)
        elif "Random" in name:
            return RandomForestTireModel(self.config)
        elif "XGBoost" in name or "Gradient" in name:
            return XGBoostTireModel(self.config)
        raise ValueError(f"Unknown model: {name}")

    def get_best_model(self) -> BaseTireModel:
        """Return the best performing model."""
        if self.best_model_name is None:
            raise RuntimeError("No evaluation performed yet. Call evaluate_all() first.")
        return self.models[self.best_model_name]

    def get_feature_importances(self) -> Dict[str, Dict[str, float]]:
        """
        Get feature importances from tree-based models.
        """
        importances = {}
        for name, model in self.models.items():
            if hasattr(model, "feature_importances"):
                imp = model.feature_importances()
                if imp:
                    importances[name] = imp
        return importances

    def generate_degradation_curves(
        self,
        compounds: List[str] = None,
        max_laps: int = 40,
        total_race_laps: int = 57,
    ) -> Dict[str, pd.DataFrame]:
        """
        Generate predicted degradation curves for each model and compound.

        Returns:
            Dict mapping model_name -> DataFrame of curves
        """
        if compounds is None:
            compounds = ["SOFT", "MEDIUM", "HARD"]

        all_curves = {}
        for name, model in self.models.items():
            if not model._fitted:
                continue

            curves = []
            for compound in compounds:
                curve = self.feature_engineer.compute_degradation_curve(
                    model=model,
                    compound=compound,
                    max_laps=max_laps,
                    total_race_laps=total_race_laps,
                )
                curve["Model"] = name
                curves.append(curve)

            all_curves[name] = pd.concat(curves, ignore_index=True)

        return all_curves

    def get_comparison_summary(self) -> str:
        """Return a formatted text summary of model comparison."""
        if not self.results:
            return "No evaluation results available."

        lines = [
            "=" * 70,
            "TIRE DEGRADATION MODEL COMPARISON",
            "=" * 70,
        ]

        for name, metrics in self.results.items():
            marker = " ★ BEST" if name == self.best_model_name else ""
            lines.append(f"\n  {name}{marker}")
            lines.append(f"    Test RMSE:  {metrics['test_rmse']:.4f}s")
            lines.append(f"    Test MAE:   {metrics['test_mae']:.4f}s")
            lines.append(f"    Test R²:    {metrics['test_r2']:.4f}")
            lines.append(f"    CV R²:      {metrics['cv_r2_mean']:.4f} ± {metrics['cv_r2_std']:.4f}")

        lines.append("\n" + "=" * 70)
        return "\n".join(lines)
