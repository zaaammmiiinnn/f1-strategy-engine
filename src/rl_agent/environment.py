"""
F1 Race Environment for Reinforcement Learning.

OpenAI Gym-style environment that wraps the race simulator
to provide a proper state/action/reward interface for RL training.
"""

from typing import Dict, List, Optional, Tuple

import numpy as np

from src.simulator.race_sim import RaceSimulator, RaceStrategy
from src.simulator.stochastic import EventType
from src.tire_model.features import TireFeatureEngineer
from src.utils.logger import get_logger
from src.utils.helpers import load_config, clamp

logger = get_logger("rl_env")


class F1RaceEnv:
    """
    Gym-compatible F1 race environment for RL training.

    State Space (8 dimensions, continuous):
        [0] current_lap / total_laps     — Race progress
        [1] tire_age / max_tire_life     — Tire wear
        [2] position / 20               — Current position
        [3] gap_ahead (clipped 0-10s)    — Gap to car in front
        [4] gap_behind (clipped 0-10s)   — Gap to car behind
        [5] compound_soft (one-hot)      — Is on soft?
        [6] compound_medium (one-hot)    — Is on medium?
        [7] compound_hard (one-hot)      — Is on hard?

    Action Space (4 discrete):
        0: Stay out
        1: Pit for Soft
        2: Pit for Medium
        3: Pit for Hard

    Reward:
        Per-lap: -lap_time (minimize time spent)
        Position change: +5 per position gained, -3 per position lost
        End-of-race: +(20 - final_position) * 10
        Penalty: -50 for illegal strategy (must use >= 2 compounds)
    """

    ACTION_NAMES = ["Stay Out", "Pit → Soft", "Pit → Medium", "Pit → Hard"]
    COMPOUNDS = ["SOFT", "MEDIUM", "HARD"]

    def __init__(self, config: Dict = None, tire_model=None):
        self.config = config or load_config()
        self._rl_cfg = self.config.get("rl_agent", {})
        self._sim_cfg = self.config.get("simulator", {})

        self.state_dim = self._rl_cfg.get("state_dim", 8)
        self.action_dim = self._rl_cfg.get("action_dim", 4)

        self.total_laps = self._sim_cfg.get("num_laps", 57)
        self.num_drivers = self._sim_cfg.get("num_drivers", 20)
        self.pit_loss = self._sim_cfg.get("pit_stop_loss", 23.0)
        self.pit_std = self._sim_cfg.get("pit_stop_std", 1.5)

        # Tire life limits
        self.tire_life = self._sim_cfg.get("tire_life", {
            "SOFT": 20, "MEDIUM": 35, "HARD": 50,
        })

        # Compound deltas
        self.compound_delta = self._sim_cfg.get("compound_base_delta", {
            "SOFT": 0.0, "MEDIUM": 0.6, "HARD": 1.2,
        })

        self.tire_model = tire_model
        self.feature_eng = TireFeatureEngineer()

        # Race state
        self._rng = np.random.default_rng()
        self._reset_state()

    def _reset_state(self):
        """Initialize all state variables."""
        self.current_lap = 0
        self.tire_compound = "MEDIUM"
        self.tire_age = 0
        self.position = 10
        self.gap_ahead = 3.0
        self.gap_behind = 3.0
        self.cumulative_time = 0.0
        self.compounds_used = {"MEDIUM"}
        self.num_stops = 0
        self.stint = 1
        self.lap_times = []
        self.positions = []
        self.done = False
        self._prev_position = self.position

    def reset(self, seed: int = None) -> np.ndarray:
        """
        Reset environment to start a new race.

        Args:
            seed: Random seed

        Returns:
            Initial state observation
        """
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        self._reset_state()

        # Randomize starting conditions slightly
        self.position = self._rng.integers(1, self.num_drivers + 1)
        self.tire_compound = self._rng.choice(self.COMPOUNDS)
        self.compounds_used = {self.tire_compound}
        self.gap_ahead = self._rng.uniform(0.5, 5.0)
        self.gap_behind = self._rng.uniform(0.5, 5.0)
        self._prev_position = self.position

        return self._get_state()

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict]:
        """
        Take one step (one lap) in the environment.

        Args:
            action: Integer action (0=stay, 1=pit soft, 2=pit medium, 3=pit hard)

        Returns:
            (next_state, reward, done, info)
        """
        if self.done:
            return self._get_state(), 0.0, True, {}

        self.current_lap += 1
        self._prev_position = self.position
        reward = 0.0

        # Execute action
        pitted = False
        if action > 0:  # Pit stop
            compound_choice = self.COMPOUNDS[action - 1]
            pit_time = self.pit_loss + self._rng.normal(0, self.pit_std)
            self.cumulative_time += max(10.0, pit_time)

            self.tire_compound = compound_choice
            self.tire_age = 0
            self.stint += 1
            self.num_stops += 1
            self.compounds_used.add(compound_choice)
            pitted = True

            # Position loss for pitting
            self.position = min(self.num_drivers, self.position + self._rng.integers(1, 3))

        self.tire_age += 1

        # Compute lap time
        lap_time = self._compute_lap_time()
        self.cumulative_time += lap_time
        self.lap_times.append(lap_time)

        # Position dynamics
        pace_delta = self._assess_pace(lap_time)
        pos_change = self._compute_position_change(pace_delta, pitted)
        self.position = int(clamp(self.position + pos_change, 1, self.num_drivers))
        self.positions.append(self.position)

        # Update gaps
        self.gap_ahead = max(0.1, self.gap_ahead + self._rng.normal(0, 0.3))
        self.gap_behind = max(0.1, self.gap_behind + self._rng.normal(0, 0.3))

        # Compute reward
        reward = self._compute_reward(lap_time, pos_change, pitted)

        # Check if race is over
        self.done = self.current_lap >= self.total_laps

        # End-of-race bonus/penalty
        if self.done:
            # Position bonus
            reward += (self.num_drivers - self.position) * 10.0

            # Must use at least 2 different compounds
            if len(self.compounds_used) < 2:
                reward -= 50.0
                logger.debug("Penalty: Only used %d compound(s)", len(self.compounds_used))

        info = {
            "lap": self.current_lap,
            "tire_age": self.tire_age,
            "compound": self.tire_compound,
            "position": self.position,
            "lap_time": lap_time,
            "cumulative_time": self.cumulative_time,
            "pitted": pitted,
            "num_stops": self.num_stops,
        }

        return self._get_state(), reward, self.done, info

    def _get_state(self) -> np.ndarray:
        """Build the state observation vector."""
        max_tire = max(self.tire_life.values())

        compound_onehot = [0.0, 0.0, 0.0]
        idx = self.COMPOUNDS.index(self.tire_compound) if self.tire_compound in self.COMPOUNDS else 1
        compound_onehot[idx] = 1.0

        state = np.array([
            self.current_lap / max(self.total_laps, 1),
            self.tire_age / max(max_tire, 1),
            self.position / self.num_drivers,
            clamp(self.gap_ahead, 0, 10) / 10.0,
            clamp(self.gap_behind, 0, 10) / 10.0,
            compound_onehot[0],
            compound_onehot[1],
            compound_onehot[2],
        ], dtype=np.float32)

        return state

    def _compute_lap_time(self) -> float:
        """Compute lap time using tire model or analytical fallback."""
        base = 90.0  # Base lap time

        if self.tire_model is not None:
            fuel_load = 1.0 - (self.current_lap / self.total_laps)
            features = self.feature_eng.get_degradation_features(
                tire_age=self.tire_age,
                compound=self.tire_compound,
                fuel_load=fuel_load,
                lap_pct=self.current_lap / self.total_laps,
                stint=self.stint,
            ).reshape(1, -1)
            try:
                pred = self.tire_model.predict(features)[0]
                if 60 < pred < 200:
                    return pred + self._rng.normal(0, 0.15)
            except Exception:
                pass

        # Analytical fallback
        compound_delta = self.compound_delta.get(self.tire_compound, 0.6)
        fuel_benefit = -0.07 * (self.total_laps - self.current_lap)
        
        # Non-linear degradation
        max_life = self.tire_life.get(self.tire_compound, 35)
        if self.tire_age <= max_life * 0.7:
            deg = 0.05 * self.tire_age
        elif self.tire_age <= max_life:
            deg = 0.05 * self.tire_age + 0.08 * (self.tire_age - max_life * 0.7)
        else:
            over = self.tire_age - max_life
            deg = 0.05 * self.tire_age + 0.4 * over

        noise = self._rng.normal(0, 0.15)
        return base + compound_delta + fuel_benefit + deg + noise

    def _assess_pace(self, lap_time: float) -> float:
        """Assess relative pace: negative = faster than average."""
        baseline = 90.0
        return lap_time - baseline

    def _compute_position_change(self, pace_delta: float, pitted: bool) -> int:
        """Estimate position change from pace and events."""
        change = 0
        if pitted:
            change += 1  # Lose a spot from pitting

        # Fast pace gains positions
        if pace_delta < -0.5:
            change -= self._rng.choice([0, 1], p=[0.6, 0.4])
        elif pace_delta > 1.0:
            change += self._rng.choice([0, 1], p=[0.7, 0.3])

        return change

    def _compute_reward(self, lap_time: float, pos_change: int, pitted: bool) -> float:
        """
        Compute reward for the current step.

        Components:
            - Lap time penalty (minimize)
            - Position change bonus/penalty
            - Tire cliff penalty
        """
        reward = 0.0

        # Lap time: normalize to ~(-1, 0) range
        reward -= (lap_time - 85.0) * 0.1

        # Position change
        if pos_change < 0:  # Gained position
            reward += abs(pos_change) * 5.0
        elif pos_change > 0:  # Lost position
            reward -= pos_change * 3.0

        # Tire cliff penalty
        max_life = self.tire_life.get(self.tire_compound, 35)
        if self.tire_age > max_life:
            reward -= 5.0

        return reward

    def get_valid_actions(self) -> List[int]:
        """Return list of valid actions for the current state."""
        valid = [0]  # Stay out is always valid

        # Can't pit on first lap or last 2 laps
        if self.current_lap <= 1 or self.current_lap >= self.total_laps - 1:
            return valid

        # Can't pit if just pitted (no consecutive pit stops)
        if self.tire_age <= 1:
            return valid

        # All pit options available
        valid.extend([1, 2, 3])
        return valid

    def render(self) -> str:
        """Return a text representation of the current state."""
        return (
            f"Lap {self.current_lap}/{self.total_laps} | "
            f"P{self.position} | {self.tire_compound} (age: {self.tire_age}) | "
            f"Stops: {self.num_stops} | Time: {self.cumulative_time:.1f}s"
        )
