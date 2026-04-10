"""
Data Preprocessor for F1 Strategy Engine.

Cleans raw lap data, removes outliers, and prepares features
for downstream ML models and simulations.
"""

from typing import Dict, Optional

import numpy as np
import pandas as pd

from src.utils.logger import get_logger
from src.utils.helpers import load_config

logger = get_logger("preprocessor")


class DataPreprocessor:
    """
    Cleans and transforms raw FastF1 lap data into
    analysis-ready DataFrames with engineered features.
    """

    def __init__(self, config: Dict = None):
        self.config = config or load_config()
        self._de_config = self.config.get("data_engine", {})
        self.outlier_threshold = self._de_config.get("outlier_threshold", 1.07)
        self.min_lap_pct = self._de_config.get("min_lap_time_pct", 0.95)

    def clean_laps(self, laps: pd.DataFrame) -> pd.DataFrame:
        """
        Remove outlier laps: in/out laps, pit laps, >107% rule,
        and laps with missing critical data.

        Args:
            laps: Raw laps DataFrame from FastF1

        Returns:
            Cleaned DataFrame
        """
        initial = len(laps)
        df = laps.copy()

        # Ensure LapTime is in seconds
        if df["LapTime"].dtype == "timedelta64[ns]":
            df["LapTimeSec"] = df["LapTime"].dt.total_seconds()
        elif "LapTimeSec" not in df.columns:
            df["LapTimeSec"] = pd.to_numeric(df["LapTime"], errors="coerce")

        # Drop rows without lap time
        df = df.dropna(subset=["LapTimeSec"])

        # Remove pit in/out laps
        if "PitInTime" in df.columns:
            df = df[df["PitInTime"].isna()]
        if "PitOutTime" in df.columns:
            df = df[df["PitOutTime"].isna()]

        # 107% Rule — filter per driver to handle different cars
        # Use median of each driver's laps as reference
        median_times = df.groupby("Driver")["LapTimeSec"].transform("median")
        upper = median_times * self.outlier_threshold
        lower = median_times * self.min_lap_pct
        df = df[(df["LapTimeSec"] <= upper) & (df["LapTimeSec"] >= lower)]

        # Remove laps with missing compound data
        df = df.dropna(subset=["Compound"])

        # Filter out unknown/test compounds
        valid_compounds = {"SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"}
        df = df[df["Compound"].str.upper().isin(valid_compounds)]

        removed = initial - len(df)
        logger.info(
            "Cleaned laps: %d → %d (removed %d outliers, %.1f%%)",
            initial, len(df), removed, 100 * removed / max(initial, 1),
        )
        return df.reset_index(drop=True)

    def compute_features(self, laps: pd.DataFrame, total_laps: int = None) -> pd.DataFrame:
        """
        Compute engineered features for tire degradation modeling.

        New columns added:
            - TireAge: laps on current set (from TyreLife or computed)
            - FuelLoadEst: estimated fuel load (decreases linearly)
            - LapPct: normalized lap position in race
            - CompoundEncoded: numeric encoding of compound
            - TireAgeSq: tire age squared (for non-linear degradation)
            - TireAgeCompound: interaction feature

        Args:
            laps: Cleaned laps DataFrame
            total_laps: Total laps in race (for fuel estimation)

        Returns:
            DataFrame with added features
        """
        df = laps.copy()

        # Ensure LapTimeSec exists
        if "LapTimeSec" not in df.columns:
            if df["LapTime"].dtype == "timedelta64[ns]":
                df["LapTimeSec"] = df["LapTime"].dt.total_seconds()
            else:
                df["LapTimeSec"] = pd.to_numeric(df["LapTime"], errors="coerce")

        # Tire Age
        if "TyreLife" in df.columns:
            df["TireAge"] = df["TyreLife"].fillna(1).astype(int)
        else:
            # Compute from stint boundaries
            df["TireAge"] = df.groupby(["Driver", "Stint"]).cumcount() + 1

        # Total laps estimation
        if total_laps is None:
            total_laps = int(df["LapNumber"].max()) if len(df) > 0 else 57

        # Fuel load estimation (linear decrease: 1.0 → 0.0 over race)
        df["FuelLoadEst"] = 1.0 - (df["LapNumber"] / total_laps)
        df["FuelLoadEst"] = df["FuelLoadEst"].clip(0, 1)

        # Normalized lap position
        df["LapPct"] = df["LapNumber"] / total_laps

        # Compound encoding
        compound_map = {"SOFT": 0, "MEDIUM": 1, "HARD": 2, "INTERMEDIATE": 3, "WET": 4}
        df["CompoundEncoded"] = df["Compound"].str.upper().map(compound_map).fillna(-1).astype(int)

        # Non-linear features
        df["TireAgeSq"] = df["TireAge"] ** 2
        df["TireAgeCubed"] = df["TireAge"] ** 3
        df["TireAgeCompound"] = df["TireAge"] * df["CompoundEncoded"]
        df["FuelTireInteraction"] = df["FuelLoadEst"] * df["TireAge"]

        # Stint number
        if "Stint" not in df.columns:
            df["Stint"] = 1  # Default if not available

        logger.info("Computed %d engineered features for %d laps", 8, len(df))
        return df

    def build_model_dataset(
        self,
        laps: pd.DataFrame,
        target_col: str = "LapTimeSec",
    ) -> pd.DataFrame:
        """
        Build a final dataset for tire degradation modeling.

        Combines cleaning + feature engineering and selects
        only the columns needed for ML training.

        Args:
            laps: Raw laps DataFrame
            target_col: Target variable column name

        Returns:
            Model-ready DataFrame
        """
        cleaned = self.clean_laps(laps)
        featured = self.compute_features(cleaned)

        feature_cols = [
            "TireAge", "TireAgeSq", "TireAgeCubed",
            "CompoundEncoded", "FuelLoadEst", "LapPct",
            "TireAgeCompound", "FuelTireInteraction", "Stint",
        ]

        # Only keep columns that exist
        available = [c for c in feature_cols if c in featured.columns]
        available.append(target_col)

        # Also keep metadata for analysis
        meta_cols = ["Driver", "LapNumber", "Compound"]
        for m in meta_cols:
            if m in featured.columns:
                available.append(m)

        result = featured[available].dropna(subset=[target_col])
        logger.info("Model dataset built: %d samples, %d features", len(result), len(available) - 1)
        return result

    def normalize_features(
        self,
        df: pd.DataFrame,
        columns: list = None,
        method: str = "zscore",
    ) -> pd.DataFrame:
        """
        Normalize numeric features.

        Args:
            df: Input DataFrame
            columns: Columns to normalize (default: all numeric)
            method: 'zscore' or 'minmax'

        Returns:
            DataFrame with normalized columns
        """
        result = df.copy()
        if columns is None:
            columns = result.select_dtypes(include=[np.number]).columns.tolist()

        for col in columns:
            if col not in result.columns:
                continue
            if method == "zscore":
                mean = result[col].mean()
                std = result[col].std()
                if std > 0:
                    result[col] = (result[col] - mean) / std
            elif method == "minmax":
                min_val = result[col].min()
                max_val = result[col].max()
                rng = max_val - min_val
                if rng > 0:
                    result[col] = (result[col] - min_val) / rng

        return result
