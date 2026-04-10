"""
Core Race Simulation Engine.

Simulates a full F1 race with tire degradation, pit stops,
traffic effects, undercut/overcut modeling, and stochastic events.
Supports both single-driver and multi-driver (full grid) modes.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.simulator.stochastic import StochasticEventGenerator, EventType
from src.tire_model.features import TireFeatureEngineer
from src.utils.logger import get_logger
from src.utils.helpers import load_config, clamp

logger = get_logger("race_sim")


@dataclass
class DriverState:
    """Mutable state for a single driver during simulation."""
    driver_id: str
    position: int
    tire_compound: str
    tire_age: int = 1
    stint: int = 1
    cumulative_time: float = 0.0
    gap_ahead: float = 5.0
    gap_behind: float = 5.0
    pitted: bool = False
    pit_laps: List[int] = field(default_factory=list)
    compounds_used: List[str] = field(default_factory=list)
    lap_times: List[float] = field(default_factory=list)
    positions: List[int] = field(default_factory=list)
    num_stops: int = 0


@dataclass
class RaceStrategy:
    """Defines a pit stop strategy."""
    pit_laps: List[int]  # Lap numbers to pit
    compounds: List[str]  # Compound sequence (including starting)
    
    def should_pit(self, lap: int) -> bool:
        return lap in self.pit_laps

    def get_compound_at_lap(self, lap: int) -> str:
        """Determine which compound is active at given lap."""
        # Find which stint we're in
        stint_idx = 0
        for pit_lap in sorted(self.pit_laps):
            if lap > pit_lap:
                stint_idx += 1
        return self.compounds[min(stint_idx, len(self.compounds) - 1)]


class RaceSimulator:
    """
    Full F1 race simulation engine.

    Integrates:
    - ML tire degradation model for lap time prediction
    - Pit stop mechanics with time loss variability
    - Traffic effects (dirty air / DRS)
    - Undercut / overcut dynamics
    - Stochastic events (SC, VSC, Yellow)
    - Multi-driver grid simulation
    """

    def __init__(self, config: Dict = None):
        self.config = config or load_config()
        self._sim_cfg = self.config.get("simulator", {})

        self.total_laps = self._sim_cfg.get("num_laps", 57)
        self.pit_loss = self._sim_cfg.get("pit_stop_loss", 23.0)
        self.pit_std = self._sim_cfg.get("pit_stop_std", 1.5)
        self.num_drivers = self._sim_cfg.get("num_drivers", 20)
        self.drs_threshold = self._sim_cfg.get("drs_threshold", 1.0)

        # Traffic parameters
        traffic = self._sim_cfg.get("traffic", {})
        self.traffic_max_loss = traffic.get("max_time_loss", 1.5)
        self.traffic_min_gap = traffic.get("min_gap_for_effect", 2.0)
        self.drs_benefit = traffic.get("drs_benefit", 0.3)

        # Compound deltas
        self.compound_delta = self._sim_cfg.get("compound_base_delta", {
            "SOFT": 0.0, "MEDIUM": 0.6, "HARD": 1.2,
            "INTERMEDIATE": 3.0, "WET": 5.0,
        })

        # Tire life limits
        self.tire_life = self._sim_cfg.get("tire_life", {
            "SOFT": 20, "MEDIUM": 35, "HARD": 50,
        })

        self.event_gen = StochasticEventGenerator(self.config)
        self.feature_eng = TireFeatureEngineer()
        self._rng = np.random.default_rng()

    def simulate_race(
        self,
        strategy: RaceStrategy,
        tire_model=None,
        base_lap_time: float = 90.0,
        seed: int = None,
        driver_id: str = "FOCUS",
    ) -> Dict:
        """
        Simulate a complete race for a single driver with a given strategy.

        Args:
            strategy: Pit stop strategy (lap numbers + compound sequence)
            tire_model: Trained tire degradation model (optional)
            base_lap_time: Base lap time in seconds (used if no tire model)
            seed: Random seed for reproducibility
            driver_id: Driver identifier

        Returns:
            Dict with race results: total_time, laps, events, etc.
        """
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self.event_gen.reset(seed)

        # Initialize driver state
        state = DriverState(
            driver_id=driver_id,
            position=10,  # Default mid-grid start
            tire_compound=strategy.compounds[0],
            compounds_used=[strategy.compounds[0]],
        )

        for lap in range(1, self.total_laps + 1):
            # Check for stochastic events
            event = self.event_gen.check_events(lap, self.total_laps)

            # Check if driver pits this lap
            if strategy.should_pit(lap):
                pit_time = self._compute_pit_loss(event)
                state.cumulative_time += pit_time
                state.num_stops += 1
                state.pit_laps.append(lap)
                state.stint += 1
                state.tire_age = 0

                # Get new compound
                new_compound = strategy.get_compound_at_lap(lap + 1)
                state.tire_compound = new_compound
                if new_compound not in state.compounds_used:
                    state.compounds_used.append(new_compound)

                state.pitted = True
            else:
                state.pitted = False

            state.tire_age += 1

            # Compute lap time
            lap_time = self._compute_lap_time(
                tire_model=tire_model,
                tire_age=state.tire_age,
                compound=state.tire_compound,
                lap=lap,
                base_lap_time=base_lap_time,
                stint=state.stint,
                event=event,
            )

            # Traffic effect
            if state.gap_ahead < self.traffic_min_gap:
                traffic_loss = self.traffic_max_loss * (
                    1.0 - state.gap_ahead / self.traffic_min_gap
                )
                # DRS benefit if within detection zone
                if state.gap_ahead <= self.drs_threshold and event == EventType.NONE:
                    traffic_loss -= self.drs_benefit
                lap_time += max(0, traffic_loss)

            state.cumulative_time += lap_time
            state.lap_times.append(lap_time)

            # Simulate position changes (simplified)
            position_change = self._estimate_position_change(
                state, lap, event
            )
            state.position = clamp(state.position + position_change, 1, self.num_drivers)
            state.positions.append(int(state.position))

            # Update gaps (simplified random model)
            state.gap_ahead = max(0.1, state.gap_ahead + self._rng.normal(0, 0.5))
            state.gap_behind = max(0.1, state.gap_behind + self._rng.normal(0, 0.5))

            # Safety car neutralizes gaps
            if event == EventType.SAFETY_CAR:
                state.gap_ahead = clamp(state.gap_ahead, 0.5, 2.0)
                state.gap_behind = clamp(state.gap_behind, 0.5, 2.0)

        # Build result
        return {
            "driver_id": driver_id,
            "total_time": state.cumulative_time,
            "final_position": int(state.position),
            "num_stops": state.num_stops,
            "pit_laps": state.pit_laps,
            "compounds_used": state.compounds_used,
            "lap_times": state.lap_times,
            "positions": state.positions,
            "events": self.event_gen.get_event_history(),
            "fastest_lap": min(state.lap_times) if state.lap_times else 0,
            "average_lap": np.mean(state.lap_times) if state.lap_times else 0,
        }

    def _compute_lap_time(
        self,
        tire_model,
        tire_age: int,
        compound: str,
        lap: int,
        base_lap_time: float,
        stint: int,
        event: EventType,
    ) -> float:
        """Compute predicted lap time using tire model or formula."""

        if event != EventType.NONE:
            return self.event_gen.get_lap_time_modifier(event, base_lap_time)

        if tire_model is not None:
            # Use ML model
            fuel_load = 1.0 - (lap / self.total_laps)
            lap_pct = lap / self.total_laps

            features = self.feature_eng.get_degradation_features(
                tire_age=tire_age,
                compound=compound,
                fuel_load=fuel_load,
                lap_pct=lap_pct,
                stint=stint,
            ).reshape(1, -1)

            try:
                lap_time = tire_model.predict(features)[0]
                # Sanity check: should be within realistic range
                if 60 < lap_time < 200:
                    return lap_time + self._rng.normal(0, 0.2)
            except Exception as e:
                logger.debug("Tire model prediction failed: %s", e)

        # Fallback: analytical model
        compound_delta = self.compound_delta.get(compound.upper(), 0.6)
        fuel_effect = -0.07 * (self.total_laps - lap)  # Fuel saves ~0.07s/lap
        degradation = self._analytical_degradation(tire_age, compound)
        noise = self._rng.normal(0, 0.15)

        return base_lap_time + compound_delta + fuel_effect + degradation + noise

    def _analytical_degradation(self, tire_age: int, compound: str) -> float:
        """
        Analytical tire degradation model (fallback).
        
        Degradation increases non-linearly with tire age:
          - SOFT: high initial grip, rapid degradation
          - MEDIUM: moderate
          - HARD: slow degradation
        """
        rates = {"SOFT": 0.08, "MEDIUM": 0.04, "HARD": 0.025,
                 "INTERMEDIATE": 0.03, "WET": 0.035}
        rate = rates.get(compound.upper(), 0.04)

        cliff_lap = self.tire_life.get(compound.upper(), 35)

        if tire_age <= cliff_lap * 0.7:
            return rate * tire_age
        elif tire_age <= cliff_lap:
            # Accelerating degradation nearing cliff
            return rate * tire_age + 0.05 * (tire_age - cliff_lap * 0.7)
        else:
            # Cliff: massive time loss
            over = tire_age - cliff_lap
            return rate * tire_age + 0.3 * over + 0.02 * over ** 2

    def _compute_pit_loss(self, event: EventType) -> float:
        """Compute time lost for a pit stop with variability."""
        base = self.pit_loss + self._rng.normal(0, self.pit_std)
        modifier = self.event_gen.get_pit_loss_modifier(event)
        return max(10.0, base * modifier)

    def _estimate_position_change(
        self, state: DriverState, lap: int, event: EventType
    ) -> int:
        """Estimate position change based on pace and events."""
        change = 0

        # Freshly pitted: usually lose a position (pit lane)
        if state.pitted:
            change += 1  # Lose ~1 position

        # Good pace relative to average: gain positions
        if state.lap_times:
            recent = state.lap_times[-1]
            if recent < 90:  # Fast lap
                change -= self._rng.choice([0, 0, 1], p=[0.5, 0.3, 0.2])
            elif recent > 95:
                change += self._rng.choice([0, 0, 1], p=[0.6, 0.2, 0.2])

        # Safety car bunches the field
        if event == EventType.SAFETY_CAR:
            change = 0

        return change

    def simulate_multi_driver(
        self,
        strategies: Dict[str, RaceStrategy],
        tire_model=None,
        base_lap_time: float = 90.0,
        seed: int = None,
    ) -> List[Dict]:
        """
        Simulate a race with multiple drivers, each with their own strategy.

        Args:
            strategies: Dict mapping driver_id to RaceStrategy
            tire_model: Shared tire degradation model
            base_lap_time: Base lap time
            seed: Random seed

        Returns:
            List of result dicts, sorted by total_time
        """
        results = []
        for i, (driver_id, strategy) in enumerate(strategies.items()):
            # Slightly different base time per driver (car performance)
            performance_delta = self._rng.uniform(-0.5, 1.5)
            driver_seed = (seed or 0) + i

            result = self.simulate_race(
                strategy=strategy,
                tire_model=tire_model,
                base_lap_time=base_lap_time + performance_delta,
                seed=driver_seed,
                driver_id=driver_id,
            )
            results.append(result)

        # Sort by total_time and assign positions
        results.sort(key=lambda r: r["total_time"])
        for pos, r in enumerate(results, 1):
            r["final_position"] = pos

        return results
