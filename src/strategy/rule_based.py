"""
Rule-Based Strategy Baseline.

Implements traditional F1 strategy heuristics:
- Fixed pit windows based on tire life
- Compound ordering preferences
- Safety car reactive pitting
- Undercut detection
"""

from typing import Dict, List, Optional

import numpy as np

from src.simulator.race_sim import RaceStrategy
from src.utils.logger import get_logger
from src.utils.helpers import load_config

logger = get_logger("rule_based")


class RuleBasedStrategy:
    """
    Heuristic-based F1 strategy engine.

    Makes pit stop decisions based on fixed rules:
    1. Pit when tire age reaches compound-specific threshold
    2. React to safety cars (pit if advantageous)
    3. Attempt undercut when gap allows
    4. Ensure two-compound regulation compliance
    """

    # Action mapping (matches RL environment)
    ACTION_STAY = 0
    ACTION_PIT_SOFT = 1
    ACTION_PIT_MEDIUM = 2
    ACTION_PIT_HARD = 3

    def __init__(self, config: Dict = None):
        self.config = config or load_config()
        rb_cfg = self.config.get("strategy", {}).get("rule_based", {})
        sim_cfg = self.config.get("simulator", {})

        # Pit windows per compound
        self.pit_windows = {
            "SOFT": rb_cfg.get("soft_pit_window", [15, 22]),
            "MEDIUM": rb_cfg.get("medium_pit_window", [25, 35]),
            "HARD": rb_cfg.get("hard_pit_window", [35, 50]),
        }

        # SC reactive threshold
        self.sc_pit_threshold = rb_cfg.get("safety_car_pit_threshold", 10)
        self.undercut_gap = rb_cfg.get("undercut_gap_threshold", 2.0)

        # Tire life limits
        self.tire_life = sim_cfg.get("tire_life", {
            "SOFT": 20, "MEDIUM": 35, "HARD": 50,
        })

    def decide_action(
        self,
        lap: int,
        total_laps: int,
        tire_age: int,
        tire_compound: str,
        position: int,
        gap_ahead: float = 5.0,
        gap_behind: float = 5.0,
        num_stops: int = 0,
        safety_car: bool = False,
        compounds_used: set = None,
    ) -> int:
        """
        Make a pit stop decision based on current race state.

        Args:
            lap: Current lap number
            total_laps: Total race laps
            tire_age: Laps on current tire set
            tire_compound: Current compound
            position: Current race position
            gap_ahead: Gap to car ahead (seconds)
            gap_behind: Gap to car behind (seconds)
            num_stops: Number of stops already made
            safety_car: Whether safety car is out
            compounds_used: Set of compounds already used

        Returns:
            Action index (0=stay, 1=soft, 2=medium, 3=hard)
        """
        if compounds_used is None:
            compounds_used = {tire_compound}

        # Can't pit first lap or last 2 laps
        if lap <= 1 or lap >= total_laps - 1:
            return self.ACTION_STAY

        # Can't pit if just pitted
        if tire_age <= 1:
            return self.ACTION_STAY

        # Limit to 3 stops max
        if num_stops >= 3:
            return self.ACTION_STAY

        # === Decision Logic ===

        # 1. Safety car opportunity
        if safety_car and tire_age >= self.sc_pit_threshold:
            compound = self._choose_compound(tire_compound, lap, total_laps, compounds_used, num_stops)
            logger.debug("SC pit: lap %d, switching to %s", lap, compound)
            return self._compound_to_action(compound)

        # 2. Mandatory compound change (if we haven't used 2 compounds and nearing end)
        remaining = total_laps - lap
        if len(compounds_used) < 2 and remaining <= 15 and num_stops == 0:
            compound = self._choose_compound(tire_compound, lap, total_laps, compounds_used, num_stops)
            return self._compound_to_action(compound)

        # 3. Tire age exceeds limit (cliff avoidance)
        max_life = self.tire_life.get(tire_compound, 35)
        if tire_age >= max_life - 2:
            compound = self._choose_compound(tire_compound, lap, total_laps, compounds_used, num_stops)
            logger.debug("Cliff pit: lap %d, age=%d", lap, tire_age)
            return self._compound_to_action(compound)

        # 4. Optimal pit window
        window = self.pit_windows.get(tire_compound, [25, 35])
        if window[0] <= tire_age <= window[1] and num_stops < 2:
            # Check if it's a good time to pit
            if self._is_good_pit_time(lap, total_laps, position, gap_behind):
                compound = self._choose_compound(tire_compound, lap, total_laps, compounds_used, num_stops)
                return self._compound_to_action(compound)

        # 5. Undercut attempt
        if (
            gap_ahead < self.undercut_gap
            and tire_age >= 10
            and num_stops < 2
            and remaining > 15
        ):
            compound = self._choose_compound(tire_compound, lap, total_laps, compounds_used, num_stops)
            logger.debug("Undercut attempt: lap %d, gap=%.1fs", lap, gap_ahead)
            return self._compound_to_action(compound)

        return self.ACTION_STAY

    def _choose_compound(
        self,
        current: str,
        lap: int,
        total_laps: int,
        compounds_used: set,
        num_stops: int,
    ) -> str:
        """Choose the best compound to switch to."""
        remaining = total_laps - lap

        # Must use different compound if only used one so far
        must_change = len(compounds_used) < 2

        if remaining <= 15:
            # Short stint: soft for pace
            choice = "SOFT"
        elif remaining <= 30:
            # Medium stint
            choice = "MEDIUM"
        else:
            # Long stint: hard for endurance
            choice = "HARD"

        # Ensure compound change for regulation
        if must_change and choice == current:
            if current == "SOFT":
                choice = "MEDIUM"
            elif current == "MEDIUM":
                choice = "HARD" if remaining > 25 else "SOFT"
            elif current == "HARD":
                choice = "MEDIUM"

        return choice

    def _compound_to_action(self, compound: str) -> int:
        """Map compound name to action index."""
        mapping = {"SOFT": 1, "MEDIUM": 2, "HARD": 3}
        return mapping.get(compound.upper(), 2)

    def _is_good_pit_time(
        self, lap: int, total_laps: int, position: int, gap_behind: float
    ) -> bool:
        """Heuristic: is this a favorable lap to pit?"""
        remaining = total_laps - lap

        # Don't pit too late or too early
        if remaining < 5 or remaining > total_laps - 5:
            return False

        # Prefer pitting with a gap behind (less position loss)
        if gap_behind > 5.0:
            return True

        # Mid-race is generally better
        race_pct = lap / total_laps
        if 0.3 < race_pct < 0.7:
            return True

        return False

    def generate_strategy(
        self,
        total_laps: int = 57,
        start_compound: str = "MEDIUM",
        strategy_type: str = "one_stop",
    ) -> RaceStrategy:
        """
        Generate a complete pre-planned strategy.

        Args:
            total_laps: Total race distance
            start_compound: Starting tire compound
            strategy_type: 'one_stop', 'two_stop', 'aggressive'

        Returns:
            RaceStrategy object
        """
        if strategy_type == "one_stop":
            if start_compound == "MEDIUM":
                pit_lap = int(total_laps * 0.55)
                return RaceStrategy(
                    pit_laps=[pit_lap],
                    compounds=["MEDIUM", "HARD"],
                )
            elif start_compound == "SOFT":
                pit_lap = int(total_laps * 0.35)
                return RaceStrategy(
                    pit_laps=[pit_lap],
                    compounds=["SOFT", "HARD"],
                )
            else:
                pit_lap = int(total_laps * 0.6)
                return RaceStrategy(
                    pit_laps=[pit_lap],
                    compounds=["HARD", "MEDIUM"],
                )

        elif strategy_type == "two_stop":
            if start_compound == "SOFT":
                return RaceStrategy(
                    pit_laps=[int(total_laps * 0.25), int(total_laps * 0.55)],
                    compounds=["SOFT", "MEDIUM", "HARD"],
                )
            else:
                return RaceStrategy(
                    pit_laps=[int(total_laps * 0.3), int(total_laps * 0.6)],
                    compounds=["MEDIUM", "HARD", "SOFT"],
                )

        elif strategy_type == "aggressive":
            return RaceStrategy(
                pit_laps=[int(total_laps * 0.2), int(total_laps * 0.45), int(total_laps * 0.7)],
                compounds=["SOFT", "SOFT", "MEDIUM", "HARD"],
            )

        # Default fallback
        return RaceStrategy(
            pit_laps=[int(total_laps * 0.5)],
            compounds=["MEDIUM", "HARD"],
        )
