"""
Monte Carlo Race Simulation.

Runs thousands of race simulations with stochastic variation
to produce distributions of outcomes and strategy comparisons.
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.simulator.race_sim import RaceSimulator, RaceStrategy
from src.utils.logger import get_logger
from src.utils.helpers import load_config

logger = get_logger("monte_carlo")


class MonteCarloSimulator:
    """
    Monte Carlo wrapper over RaceSimulator.

    Runs N simulations with varying random seeds to produce
    statistical distributions of race outcomes.
    """

    def __init__(self, config: Dict = None):
        self.config = config or load_config()
        mc_cfg = self.config.get("monte_carlo", {})
        self.n_sims = mc_cfg.get("num_simulations", 500)
        self.confidence = mc_cfg.get("confidence_level", 0.95)

        self.race_sim = RaceSimulator(self.config)

    def run(
        self,
        strategy: RaceStrategy,
        tire_model=None,
        base_lap_time: float = 90.0,
        n_simulations: int = None,
        show_progress: bool = True,
    ) -> Dict:
        """
        Run Monte Carlo simulations for a single strategy.

        Args:
            strategy: Pit stop strategy
            tire_model: Trained tire degradation model
            base_lap_time: Base lap time in seconds
            n_simulations: Override number of simulations
            show_progress: Show progress bar

        Returns:
            Dict with:
                - total_times: array of total race times
                - positions: array of finishing positions
                - stats: summary statistics
                - individual_results: list of result dicts
        """
        n = n_simulations or self.n_sims
        logger.info("Running Monte Carlo: %d simulations", n)

        total_times = []
        positions = []
        num_events = []
        all_results = []

        iterator = range(n)
        if show_progress:
            iterator = tqdm(iterator, desc="Monte Carlo", unit="sim")

        for i in iterator:
            result = self.race_sim.simulate_race(
                strategy=strategy,
                tire_model=tire_model,
                base_lap_time=base_lap_time,
                seed=i * 137 + 42,  # Deterministic but varied seeds
            )
            total_times.append(result["total_time"])
            positions.append(result["final_position"])
            num_events.append(len(result["events"]))
            all_results.append(result)

        total_times = np.array(total_times)
        positions = np.array(positions)

        # Compute statistics
        alpha = 1 - self.confidence
        stats = {
            "mean_time": float(np.mean(total_times)),
            "std_time": float(np.std(total_times)),
            "median_time": float(np.median(total_times)),
            "ci_lower": float(np.percentile(total_times, alpha / 2 * 100)),
            "ci_upper": float(np.percentile(total_times, (1 - alpha / 2) * 100)),
            "mean_position": float(np.mean(positions)),
            "median_position": float(np.median(positions)),
            "p_podium": float(np.mean(positions <= 3)),
            "p_points": float(np.mean(positions <= 10)),
            "p_win": float(np.mean(positions == 1)),
            "best_time": float(np.min(total_times)),
            "worst_time": float(np.max(total_times)),
            "avg_events": float(np.mean(num_events)),
            "position_distribution": {
                int(p): float(np.mean(positions == p))
                for p in range(1, 21)
            },
        }

        logger.info(
            "Monte Carlo results — Mean time: %.1fs (±%.1fs), "
            "Mean pos: %.1f, P(podium): %.1f%%, P(points): %.1f%%",
            stats["mean_time"], stats["std_time"],
            stats["mean_position"],
            stats["p_podium"] * 100,
            stats["p_points"] * 100,
        )

        return {
            "total_times": total_times,
            "positions": positions,
            "stats": stats,
            "individual_results": all_results,
            "strategy": {
                "pit_laps": strategy.pit_laps,
                "compounds": strategy.compounds,
            },
        }

    def compare_strategies(
        self,
        strategies: Dict[str, RaceStrategy],
        tire_model=None,
        base_lap_time: float = 90.0,
        n_simulations: int = None,
    ) -> pd.DataFrame:
        """
        Compare multiple strategies via Monte Carlo.

        Args:
            strategies: Dict mapping strategy_name -> RaceStrategy
            tire_model: Trained tire degradation model
            base_lap_time: Base lap time
            n_simulations: Override simulation count

        Returns:
            DataFrame with comparison metrics for each strategy
        """
        logger.info("Comparing %d strategies", len(strategies))

        comparison = {}
        results = {}

        for name, strategy in strategies.items():
            logger.info("Running strategy: %s", name)
            mc_result = self.run(
                strategy=strategy,
                tire_model=tire_model,
                base_lap_time=base_lap_time,
                n_simulations=n_simulations,
                show_progress=True,
            )
            comparison[name] = mc_result["stats"]
            results[name] = mc_result

        # Build comparison DataFrame
        df = pd.DataFrame(comparison).T
        df.index.name = "Strategy"

        # Add strategy details
        for name, strategy in strategies.items():
            df.loc[name, "pit_laps"] = str(strategy.pit_laps)
            df.loc[name, "compounds"] = str(strategy.compounds)

        # Rank strategies
        df = df.sort_values("mean_time")
        df["rank"] = range(1, len(df) + 1)

        logger.info("Strategy comparison complete. Best: %s", df.index[0])
        return df

    def analyze_strategy_robustness(
        self,
        strategy: RaceStrategy,
        tire_model=None,
        base_lap_time: float = 90.0,
        n_simulations: int = 200,
    ) -> Dict:
        """
        Analyze how robust a strategy is to safety cars.

        Runs simulations and groups results by number of safety car events.

        Returns:
            Dict with per-event-count statistics
        """
        mc_result = self.run(
            strategy=strategy,
            tire_model=tire_model,
            base_lap_time=base_lap_time,
            n_simulations=n_simulations,
            show_progress=False,
        )

        # Group by SC count
        groups = {}
        for res in mc_result["individual_results"]:
            sc_count = sum(
                1 for e in res["events"]
                if e["type"] == "safety_car"
            )
            if sc_count not in groups:
                groups[sc_count] = {"times": [], "positions": []}
            groups[sc_count]["times"].append(res["total_time"])
            groups[sc_count]["positions"].append(res["final_position"])

        robustness = {}
        for sc_count, data in sorted(groups.items()):
            robustness[f"{sc_count}_safety_cars"] = {
                "count": len(data["times"]),
                "mean_time": float(np.mean(data["times"])),
                "mean_position": float(np.mean(data["positions"])),
                "std_time": float(np.std(data["times"])),
            }

        return robustness
