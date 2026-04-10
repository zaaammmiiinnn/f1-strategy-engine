"""
Feature Engineering for Tire Degradation Modeling.

Transforms raw lap data into ML-ready feature matrices
with compound encoding, interaction terms, and track characteristics.
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.utils.logger import get_logger

logger = get_logger("tire_features")


class TireFeatureEngineer:
    """
    Transforms preprocessed lap data into feature matrices
    suitable for tire degradation ML models.
    """

    # Feature columns used for modeling
    FEATURE_COLS = [
        "TireAge",
        "TireAgeSq",
        "TireAgeCubed",
        "CompoundEncoded",
        "FuelLoadEst",
        "LapPct",
        "TireAgeCompound",
        "FuelTireInteraction",
        "Stint",
    ]

    # One-hot compound columns
    COMPOUND_ONEHOT = [
        "Compound_SOFT",
        "Compound_MEDIUM",
        "Compound_HARD",
        "Compound_INTERMEDIATE",
        "Compound_WET",
    ]

    def __init__(self):
        self._fitted = False
        self._feature_means = {}
        self._feature_stds = {}

    def transform(
        self,
        df: pd.DataFrame,
        target_col: str = "LapTimeSec",
        include_onehot: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """
        Transform DataFrame into feature matrix X and target vector y.

        Args:
            df: Preprocessed DataFrame with engineered features
            target_col: Name of the target column
            include_onehot: Whether to include one-hot encoded compounds

        Returns:
            Tuple of (X, y, feature_names)
        """
        feature_cols = [c for c in self.FEATURE_COLS if c in df.columns]

        if include_onehot and "Compound" in df.columns:
            # Create one-hot encoding
            dummies = pd.get_dummies(
                df["Compound"].str.upper(), prefix="Compound"
            )
            for c in self.COMPOUND_ONEHOT:
                if c not in dummies.columns:
                    dummies[c] = 0
            dummies = dummies[
                [c for c in self.COMPOUND_ONEHOT if c in dummies.columns]
            ]

            X_df = pd.concat([df[feature_cols].reset_index(drop=True), dummies.reset_index(drop=True)], axis=1)
            feature_names = feature_cols + [c for c in self.COMPOUND_ONEHOT if c in dummies.columns]
        else:
            X_df = df[feature_cols]
            feature_names = feature_cols

        X = X_df.values.astype(np.float64)
        y = df[target_col].values.astype(np.float64)

        # Handle NaN/inf
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        valid = np.isfinite(y)
        X = X[valid]
        y = y[valid]

        logger.info(
            "Feature matrix: %d samples × %d features", X.shape[0], X.shape[1]
        )
        return X, y, feature_names

    def get_degradation_features(
        self,
        tire_age: int,
        compound: str,
        fuel_load: float,
        lap_pct: float,
        stint: int = 1,
    ) -> np.ndarray:
        """
        Create a single feature vector for prediction.

        Used during simulation to predict lap time given current state.

        Args:
            tire_age: Laps on current tire set
            compound: Tire compound name
            fuel_load: Estimated fuel load (0-1)
            lap_pct: Normalized lap position (0-1)
            stint: Current stint number

        Returns:
            1D numpy array of features
        """
        compound_map = {"SOFT": 0, "MEDIUM": 1, "HARD": 2, "INTERMEDIATE": 3, "WET": 4}
        comp_enc = compound_map.get(compound.upper(), 1)

        features = [
            tire_age,
            tire_age ** 2,
            tire_age ** 3,
            comp_enc,
            fuel_load,
            lap_pct,
            tire_age * comp_enc,
            fuel_load * tire_age,
            stint,
        ]

        # One-hot encoding
        onehot = [0] * 5
        idx = compound_map.get(compound.upper(), 1)
        if 0 <= idx < 5:
            onehot[idx] = 1
        features.extend(onehot)

        return np.array(features, dtype=np.float64)

    def compute_degradation_curve(
        self,
        model,
        compound: str,
        max_laps: int = 40,
        total_race_laps: int = 57,
        start_lap: int = 1,
        stint: int = 1,
    ) -> pd.DataFrame:
        """
        Generate a full degradation curve for a compound using a trained model.

        Args:
            model: Trained tire model with predict() method
            compound: Tire compound
            max_laps: Number of laps to simulate
            total_race_laps: Total race distance
            start_lap: Starting lap number
            stint: Stint number

        Returns:
            DataFrame with TireAge, PredictedLapTime columns
        """
        results = []
        for age in range(1, max_laps + 1):
            lap_num = start_lap + age - 1
            lap_pct = lap_num / total_race_laps
            fuel_load = 1.0 - lap_pct

            feat = self.get_degradation_features(
                tire_age=age,
                compound=compound,
                fuel_load=fuel_load,
                lap_pct=lap_pct,
                stint=stint,
            ).reshape(1, -1)

            pred = model.predict(feat)[0]
            results.append({
                "TireAge": age,
                "LapNumber": lap_num,
                "PredictedLapTime": pred,
                "Compound": compound.upper(),
            })

        return pd.DataFrame(results)
