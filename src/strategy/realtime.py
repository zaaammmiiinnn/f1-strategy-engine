"""
Real-Time Strategy Engine.

Provides lap-by-lap strategy recommendations during a race,
combining the RL agent, Monte Carlo simulations, and explainable AI.
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.rl_agent.dqn import DQNAgent
from src.rl_agent.environment import F1RaceEnv
from src.simulator.race_sim import RaceSimulator, RaceStrategy
from src.simulator.monte_carlo import MonteCarloSimulator
from src.strategy.rule_based import RuleBasedStrategy
from src.utils.logger import get_logger
from src.utils.helpers import load_config

logger = get_logger("realtime")


class RealtimeStrategyEngine:
    """
    Live race strategy recommendation system.

    At each lap:
    1. Updates race state from telemetry
    2. Queries RL agent for action scores
    3. Runs quick Monte Carlo for validation
    4. Produces actionable recommendation with explanation
    """

    ACTIONS = ["STAY OUT", "BOX → SOFT", "BOX → MEDIUM", "BOX → HARD"]
    COMPOUNDS = ["SOFT", "MEDIUM", "HARD"]

    def __init__(self, config: Dict = None, tire_model=None, rl_agent: DQNAgent = None):
        self.config = config or load_config()
        rt_cfg = self.config.get("strategy", {}).get("realtime", {})

        self.quick_sim_count = rt_cfg.get("quick_sim_count", 100)
        self.decision_threshold = rt_cfg.get("decision_threshold", 0.6)

        self.tire_model = tire_model
        self.agent = rl_agent or DQNAgent(config=self.config)
        self.env = F1RaceEnv(config=self.config, tire_model=tire_model)
        self.rule_based = RuleBasedStrategy(config=self.config)
        self.mc_sim = MonteCarloSimulator(config=self.config)

        # State tracking
        self.race_log: List[Dict] = []
        self.recommendations: List[Dict] = []

    def update_state(
        self,
        lap: int,
        tire_age: int,
        tire_compound: str,
        position: int,
        gap_ahead: float,
        gap_behind: float,
        lap_time: float = 0,
        num_stops: int = 0,
        compounds_used: set = None,
        safety_car: bool = False,
    ) -> Dict:
        """
        Update race state and generate recommendation.

        Args:
            lap: Current lap number
            tire_age: Laps on current tire set
            tire_compound: Current tire compound
            position: Current race position
            gap_ahead: Gap to car ahead
            gap_behind: Gap to car behind
            lap_time: Last lap time
            num_stops: Pit stops made
            compounds_used: Set of compounds used
            safety_car: Whether SC is active

        Returns:
            Recommendation dict with action, confidence, explanation
        """
        if compounds_used is None:
            compounds_used = {tire_compound}

        # Build state vector for RL agent
        total_laps = self.env.total_laps
        max_tire = max(self.env.tire_life.values())
        compound_onehot = [0.0, 0.0, 0.0]
        if tire_compound in self.COMPOUNDS:
            compound_onehot[self.COMPOUNDS.index(tire_compound)] = 1.0

        state = np.array([
            lap / total_laps,
            tire_age / max_tire,
            position / 20,
            min(gap_ahead, 10) / 10,
            min(gap_behind, 10) / 10,
            compound_onehot[0],
            compound_onehot[1],
            compound_onehot[2],
        ], dtype=np.float32)

        # 1. RL Agent Q-values
        q_values = self.agent.get_q_values(state)
        action_probs = self.agent.get_action_probabilities(state)
        rl_action = int(np.argmax(q_values))

        # 2. Rule-based recommendation
        rb_action = self.rule_based.decide_action(
            lap=lap,
            total_laps=total_laps,
            tire_age=tire_age,
            tire_compound=tire_compound,
            position=position,
            gap_ahead=gap_ahead,
            gap_behind=gap_behind,
            num_stops=num_stops,
            safety_car=safety_car,
            compounds_used=compounds_used,
        )

        # 3. Combine signals
        recommendation = self._combine_signals(
            rl_action=rl_action,
            rb_action=rb_action,
            q_values=q_values,
            action_probs=action_probs,
            lap=lap,
            tire_age=tire_age,
            tire_compound=tire_compound,
            position=position,
            gap_ahead=gap_ahead,
            num_stops=num_stops,
            compounds_used=compounds_used,
            safety_car=safety_car,
        )

        # 4. Generate explanation (XAI)
        explanation = self._explain_decision(
            recommendation=recommendation,
            q_values=q_values,
            action_probs=action_probs,
            lap=lap,
            total_laps=total_laps,
            tire_age=tire_age,
            tire_compound=tire_compound,
            position=position,
            gap_ahead=gap_ahead,
            gap_behind=gap_behind,
            num_stops=num_stops,
            safety_car=safety_car,
        )

        result = {
            "lap": lap,
            "action": recommendation["action"],
            "action_name": self.ACTIONS[recommendation["action"]],
            "confidence": recommendation["confidence"],
            "rl_action": rl_action,
            "rb_action": rb_action,
            "q_values": q_values.tolist(),
            "action_probs": action_probs.tolist(),
            "explanation": explanation,
            "tire_age": tire_age,
            "tire_compound": tire_compound,
            "position": position,
        }

        self.race_log.append(result)
        self.recommendations.append(result)

        return result

    def _combine_signals(
        self,
        rl_action: int,
        rb_action: int,
        q_values: np.ndarray,
        action_probs: np.ndarray,
        **kwargs,
    ) -> Dict:
        """
        Combine RL and rule-based recommendations.

        If both agree → high confidence.
        If they disagree → use RL with moderate confidence.
        Safety-critical overrides for regulation compliance.
        """
        tire_age = kwargs.get("tire_age", 0)
        tire_compound = kwargs.get("tire_compound", "MEDIUM")
        lap = kwargs.get("lap", 0)
        num_stops = kwargs.get("num_stops", 0)
        compounds_used = kwargs.get("compounds_used", set())
        safety_car = kwargs.get("safety_car", False)

        # Both agree
        if rl_action == rb_action:
            return {"action": rl_action, "confidence": 0.9}

        # Safety car override: always pit if tire age is high
        max_life = self.env.tire_life.get(tire_compound, 35)
        if safety_car and tire_age > max_life * 0.5:
            return {"action": rb_action, "confidence": 0.85}

        # Regulation compliance: must use 2 compounds
        remaining = self.env.total_laps - lap
        if len(compounds_used) < 2 and remaining <= 10 and num_stops == 0:
            return {"action": rb_action, "confidence": 0.95}

        # Tire cliff imminent
        if tire_age >= max_life - 1:
            return {"action": rb_action, "confidence": 0.9}

        # Default: trust RL agent
        confidence = float(action_probs[rl_action])
        return {"action": rl_action, "confidence": min(0.8, confidence)}

    def _explain_decision(
        self,
        recommendation: Dict,
        q_values: np.ndarray,
        action_probs: np.ndarray,
        **kwargs,
    ) -> str:
        """
        Generate a human-readable explanation for the strategy decision.

        This is the Explainable AI (XAI) component.
        """
        action = recommendation["action"]
        action_name = self.ACTIONS[action]
        confidence = recommendation["confidence"]

        lap = kwargs.get("lap", 0)
        total_laps = kwargs.get("total_laps", 57)
        tire_age = kwargs.get("tire_age", 0)
        tire_compound = kwargs.get("tire_compound", "MEDIUM")
        position = kwargs.get("position", 10)
        gap_ahead = kwargs.get("gap_ahead", 5.0)
        gap_behind = kwargs.get("gap_behind", 5.0)
        num_stops = kwargs.get("num_stops", 0)
        safety_car = kwargs.get("safety_car", False)

        remaining = total_laps - lap
        max_life = self.env.tire_life.get(tire_compound, 35)
        tire_usage_pct = tire_age / max(max_life, 1) * 100

        reasons = []

        if action == 0:  # Stay out
            reasons.append(f"Current {tire_compound} tires at {tire_usage_pct:.0f}% life ({tire_age}/{max_life} laps)")
            if tire_age < max_life * 0.6:
                reasons.append("Tires still have significant life remaining")
            if position <= 5:
                reasons.append(f"P{position} — track position is valuable, avoid pit stop loss")
            if gap_behind < 2:
                reasons.append(f"Gap behind only {gap_behind:.1f}s — pitting risks losing position")
        else:
            # Pit stop
            if tire_age >= max_life - 2:
                reasons.append(f"⚠️ {tire_compound} tires at cliff ({tire_age} laps): degradation is critical")
            if safety_car:
                reasons.append("🚨 Safety car active — minimal time loss for pit stop")
            if gap_ahead < 2.0 and action > 0:
                reasons.append(f"Undercut opportunity: gap ahead {gap_ahead:.1f}s — fresh tires could gain position")
            if gap_behind > 5.0:
                reasons.append(f"Safe pit window: {gap_behind:.1f}s gap behind covers pit loss")
            if remaining <= 20:
                reasons.append(f"Only {remaining} laps remaining — final stint compound choice")

            target_compound = self.COMPOUNDS[action - 1] if 1 <= action <= 3 else "MEDIUM"
            reasons.append(f"→ Switch to {target_compound} for optimal pace in the remaining {remaining} laps")

        # Q-value context
        q_str = ", ".join(
            f"{self.ACTIONS[i]}: {q:.1f}" for i, q in enumerate(q_values)
        )
        reasons.append(f"AI confidence: {confidence:.0%} | Q-values: [{q_str}]")

        return " | ".join(reasons)

    def get_race_log(self) -> pd.DataFrame:
        """Return the full race log as a DataFrame."""
        if not self.race_log:
            return pd.DataFrame()
        return pd.DataFrame(self.race_log)

    def reset(self) -> None:
        """Reset for a new race."""
        self.race_log = []
        self.recommendations = []

    def simulate_live_race(
        self, total_laps: int = None, start_compound: str = "MEDIUM"
    ) -> pd.DataFrame:
        """
        Simulate a full live race with lap-by-lap recommendations.

        Returns:
            DataFrame with all lap records and recommendations
        """
        if total_laps is None:
            total_laps = self.env.total_laps

        self.reset()
        self.env.total_laps = total_laps
        state = self.env.reset()
        self.env.tire_compound = start_compound

        for lap in range(1, total_laps + 1):
            # Get recommendation
            rec = self.update_state(
                lap=lap,
                tire_age=self.env.tire_age + 1,
                tire_compound=self.env.tire_compound,
                position=self.env.position,
                gap_ahead=self.env.gap_ahead,
                gap_behind=self.env.gap_behind,
                num_stops=self.env.num_stops,
                compounds_used=self.env.compounds_used,
            )

            # Execute recommended action
            action = rec["action"]
            state, reward, done, info = self.env.step(action)

            if done:
                break

        return self.get_race_log()
