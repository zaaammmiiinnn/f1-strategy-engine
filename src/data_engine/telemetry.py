"""
FastF1 Telemetry Data Engine.

Provides a robust data ingestion, caching, and retrieval service
for Formula 1 session data using the FastF1 API.
"""

import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import fastf1
import pandas as pd
import numpy as np

from src.utils.logger import get_logger
from src.utils.helpers import load_config, timer_decorator

logger = get_logger("data_engine")


class DataEngine:
    """
    Core data service for F1 telemetry ingestion and retrieval.
    
    Wraps FastF1 API calls with caching, error handling, and
    convenience methods for strategy-relevant data extraction.
    """

    def __init__(self, config: Dict = None):
        self.config = config or load_config()
        self._de_config = self.config.get("data_engine", {})
        
        # Setup FastF1 cache
        cache_dir = Path(self._de_config.get("cache_dir", "cache"))
        cache_dir.mkdir(parents=True, exist_ok=True)
        fastf1.Cache.enable_cache(str(cache_dir))
        
        self._session = None
        self._laps = None
        self._session_info = {}
        
        logger.info("DataEngine initialized with cache at: %s", cache_dir)

    @timer_decorator
    def load_session(
        self,
        year: int = None,
        gp: str = None,
        session_type: str = None,
    ) -> None:
        """
        Load an F1 session and cache internally.

        Args:
            year: Season year (e.g. 2024)
            gp: Grand Prix name or round number (e.g. 'Bahrain', 1)
            session_type: 'R', 'Q', 'FP1', 'FP2', 'FP3', 'S', 'SS'
        """
        year = year or self._de_config.get("default_year", 2024)
        gp = gp or self._de_config.get("default_gp", "Bahrain")
        session_type = session_type or self._de_config.get("default_session", "R")

        logger.info("Loading session: %d %s %s", year, gp, session_type)

        try:
            self._session = fastf1.get_session(year, gp, session_type)
            self._session.load()
            self._laps = self._session.laps
            
            self._session_info = {
                "year": year,
                "gp": gp,
                "session_type": session_type,
                "event_name": str(self._session.event["EventName"]),
                "total_laps": int(self._laps["LapNumber"].max())
                    if self._laps is not None and len(self._laps) > 0 else 0,
                "num_drivers": len(self._session.drivers) if self._session.drivers is not None else 0,
            }
            
            logger.info(
                "Session loaded: %s — %d laps, %d drivers",
                self._session_info["event_name"],
                self._session_info["total_laps"],
                self._session_info["num_drivers"],
            )
        except Exception as e:
            logger.error("Failed to load session: %s", e)
            raise

    def _ensure_loaded(self) -> None:
        """Raise if no session is loaded."""
        if self._session is None or self._laps is None:
            raise RuntimeError("No session loaded. Call load_session() first.")

    def get_laps(self, driver: str = None) -> pd.DataFrame:
        """
        Get lap data, optionally filtered by driver abbreviation.

        Args:
            driver: 3-letter driver code (e.g. 'VER', 'HAM')

        Returns:
            DataFrame of lap records
        """
        self._ensure_loaded()
        laps = self._laps.copy()
        
        if driver is not None:
            laps = laps.pick_drivers(driver)
        
        return laps

    def get_tire_stints(self, driver: str) -> pd.DataFrame:
        """
        Extract tire stint information for a driver.

        Returns DataFrame with columns:
            Stint, Compound, StintLength, StartLap, EndLap
        """
        self._ensure_loaded()
        driver_laps = self._laps.pick_drivers(driver)

        stints = (
            driver_laps.groupby(["Stint", "Compound"])
            .agg(
                StintLength=("LapNumber", "count"),
                StartLap=("LapNumber", "min"),
                EndLap=("LapNumber", "max"),
            )
            .reset_index()
        )
        return stints

    def get_pit_stops(self, driver: str = None) -> pd.DataFrame:
        """
        Extract pit stop records for a driver or all drivers.

        Returns DataFrame with pit stop lap numbers and durations.
        """
        self._ensure_loaded()
        laps = self._laps.copy()
        
        if driver:
            laps = laps.pick_drivers(driver)

        # Pit stops are indicated by PitInTime/PitOutTime columns
        pit_laps = laps[laps["PitInTime"].notna()].copy()

        if len(pit_laps) > 0 and "PitOutTime" in pit_laps.columns:
            try:
                pit_in = pd.to_timedelta(pit_laps["PitInTime"])
                pit_out = pd.to_timedelta(pit_laps["PitOutTime"])
                pit_laps = pit_laps.assign(
                    PitDuration=(pit_out - pit_in).dt.total_seconds()
                )
            except Exception:
                pit_laps = pit_laps.assign(PitDuration=np.nan)

        return pit_laps[
            ["Driver", "LapNumber", "Compound", "TyreLife", "PitDuration"]
        ].reset_index(drop=True)

    def get_weather(self) -> Optional[pd.DataFrame]:
        """
        Retrieve weather data from the session (if available).

        Returns:
            DataFrame with weather readings, or None if unavailable
        """
        self._ensure_loaded()
        try:
            weather = self._session.weather_data
            if weather is not None and len(weather) > 0:
                logger.info("Weather data retrieved: %d records", len(weather))
                return weather
        except Exception as e:
            logger.warning("Weather data unavailable: %s", e)
        return None

    def get_all_drivers(self) -> List[str]:
        """Return list of 3-letter driver abbreviations in the session."""
        self._ensure_loaded()
        return sorted(
            self._laps["Driver"].unique().tolist()
        )

    def get_race_info(self) -> Dict:
        """Return session metadata."""
        self._ensure_loaded()
        return self._session_info.copy()

    def get_driver_summary(self, driver: str) -> Dict:
        """
        Produce a summary dict for a specific driver's race.

        Returns:
            finish_position, total_time, num_pit_stops, compounds_used, fastest_lap
        """
        self._ensure_loaded()
        driver_laps = self._laps.pick_drivers(driver)

        if len(driver_laps) == 0:
            return {}

        lap_times = driver_laps["LapTime"].dropna()
        lap_times_sec = lap_times.dt.total_seconds()

        return {
            "driver": driver,
            "finish_position": int(driver_laps["Position"].iloc[-1])
                if "Position" in driver_laps.columns else None,
            "total_time": float(lap_times_sec.sum()),
            "num_pit_stops": int(driver_laps["PitInTime"].notna().sum()),
            "compounds_used": driver_laps["Compound"].unique().tolist(),
            "fastest_lap": float(lap_times_sec.min()) if len(lap_times_sec) > 0 else None,
            "num_laps": len(driver_laps),
        }

    def build_training_data(
        self,
        sessions: List[Tuple[int, str, str]] = None,
    ) -> pd.DataFrame:
        """
        Build an aggregated training dataset from multiple sessions.

        Args:
            sessions: List of (year, gp, session_type) tuples.
                      Defaults to using the currently loaded session.

        Returns:
            Combined DataFrame ready for modeling
        """
        if sessions is None:
            self._ensure_loaded()
            return self._laps.copy()

        all_laps = []
        for year, gp, stype in sessions:
            try:
                logger.info("Loading training data: %d %s %s", year, gp, stype)
                session = fastf1.get_session(year, gp, stype)
                session.load()
                laps = session.laps.copy()
                laps["Year"] = year
                laps["GP"] = gp
                all_laps.append(laps)
            except Exception as e:
                logger.warning("Skipping %d %s: %s", year, gp, e)

        if not all_laps:
            raise ValueError("No sessions produced valid data.")

        combined = pd.concat(all_laps, ignore_index=True)
        logger.info("Training dataset built: %d total lap records", len(combined))
        return combined

    def save_cache(self, data: pd.DataFrame, name: str) -> None:
        """Pickle a DataFrame to the cache directory."""
        path = Path(self._de_config.get("cache_dir", "cache")) / f"{name}.pkl"
        with open(path, "wb") as f:
            pickle.dump(data, f)
        logger.info("Cached data to %s", path)

    def load_cache(self, name: str) -> Optional[pd.DataFrame]:
        """Load a pickled DataFrame from the cache directory."""
        path = Path(self._de_config.get("cache_dir", "cache")) / f"{name}.pkl"
        if path.exists():
            with open(path, "rb") as f:
                data = pickle.load(f)
            logger.info("Loaded cached data from %s", path)
            return data
        return None
