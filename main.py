"""
F1 Strategy Engine — Main Pipeline Orchestrator.

Orchestrates the full pipeline:
1. Data ingestion & preprocessing
2. Tire model training & evaluation
3. Race simulation & Monte Carlo
4. RL agent training
5. Real-time strategy demonstration
"""

import sys
import argparse
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

from src.utils.logger import get_logger, setup_logging
from src.utils.helpers import load_config
from src.data_engine.telemetry import DataEngine
from src.data_engine.preprocessor import DataPreprocessor
from src.tire_model.models import LinearTireModel, RandomForestTireModel, XGBoostTireModel
from src.tire_model.evaluator import ModelEvaluator
from src.simulator.race_sim import RaceSimulator, RaceStrategy
from src.simulator.monte_carlo import MonteCarloSimulator
from src.rl_agent.trainer import RLTrainer
from src.strategy.rule_based import RuleBasedStrategy
from src.strategy.realtime import RealtimeStrategyEngine


logger = get_logger("main")


def run_data_pipeline(config: dict) -> pd.DataFrame:
    """Step 1: Load and preprocess race data."""
    logger.info("=" * 60)
    logger.info("STEP 1: DATA PIPELINE")
    logger.info("=" * 60)

    engine = DataEngine(config)
    engine.load_session()
    
    info = engine.get_race_info()
    logger.info("Race: %s %d", info["event_name"], info["year"])
    logger.info("Total laps: %d, Drivers: %d", info["total_laps"], info["num_drivers"])
    
    # Get all lap data
    laps = engine.get_laps()
    logger.info("Raw lap data: %d records", len(laps))
    
    # Preprocess
    preprocessor = DataPreprocessor(config)
    model_data = preprocessor.build_model_dataset(laps, target_col="LapTimeSec")
    
    # Cache for later use
    engine.save_cache(model_data, "model_dataset")
    
    return model_data


def run_tire_model(config: dict, data: pd.DataFrame) -> object:
    """Step 2: Train and evaluate tire degradation models."""
    logger.info("=" * 60)
    logger.info("STEP 2: TIRE DEGRADATION MODELING")
    logger.info("=" * 60)

    evaluator = ModelEvaluator(config)
    evaluator.register_models()
    
    comparison = evaluator.evaluate_all(data)
    logger.info("\n%s", evaluator.get_comparison_summary())
    
    # Feature importances
    importances = evaluator.get_feature_importances()
    for model_name, imp in importances.items():
        sorted_imp = sorted(imp.items(), key=lambda x: x[1], reverse=True)
        logger.info("%s — Top features:", model_name)
        for feat, score in sorted_imp[:5]:
            logger.info("  %s: %.4f", feat, score)
    
    best_model = evaluator.get_best_model()
    logger.info("Best model selected: %s", best_model.name)
    
    # Save best model
    best_model.save("models/best_tire_model.pkl")
    
    return best_model


def run_simulation(config: dict, tire_model=None) -> dict:
    """Step 3: Run Monte Carlo race simulation."""
    logger.info("=" * 60)
    logger.info("STEP 3: RACE SIMULATION")
    logger.info("=" * 60)

    rb = RuleBasedStrategy(config)
    mc = MonteCarloSimulator(config)
    
    # Define strategies to compare
    strategies = {
        "One-Stop (M→H)": rb.generate_strategy(
            total_laps=config.get("simulator", {}).get("num_laps", 57),
            start_compound="MEDIUM",
            strategy_type="one_stop",
        ),
        "One-Stop (S→H)": rb.generate_strategy(
            total_laps=config.get("simulator", {}).get("num_laps", 57),
            start_compound="SOFT",
            strategy_type="one_stop",
        ),
        "Two-Stop (S→M→H)": rb.generate_strategy(
            total_laps=config.get("simulator", {}).get("num_laps", 57),
            start_compound="SOFT",
            strategy_type="two_stop",
        ),
        "Aggressive (S→S→M→H)": rb.generate_strategy(
            total_laps=config.get("simulator", {}).get("num_laps", 57),
            start_compound="SOFT",
            strategy_type="aggressive",
        ),
    }

    logger.info("Comparing %d strategies...", len(strategies))
    comparison = mc.compare_strategies(
        strategies=strategies,
        tire_model=tire_model,
        n_simulations=200,
    )
    
    logger.info("\nStrategy Comparison Results:")
    logger.info("\n%s", comparison[["mean_time", "std_time", "mean_position", "p_podium", "p_points"]].to_string())
    
    return {
        "comparison": comparison,
        "strategies": strategies,
    }


def run_rl_training(config: dict, tire_model=None) -> dict:
    """Step 4: Train the RL agent."""
    logger.info("=" * 60)
    logger.info("STEP 4: RL AGENT TRAINING")
    logger.info("=" * 60)

    trainer = RLTrainer(config=config, tire_model=tire_model)
    
    # Use fewer episodes for initial run (override config)
    results = trainer.train(num_episodes=2000)
    
    # Save training data
    training_data = trainer.get_training_data()
    training_data.to_csv("models/rl_training_data.csv", index=False)
    
    comparison_data = trainer.get_comparison_data()
    comparison_data.to_csv("models/rl_comparison_data.csv", index=False)
    
    return results


def run_realtime_demo(config: dict, tire_model=None) -> None:
    """Step 5: Run a real-time strategy demonstration."""
    logger.info("=" * 60)
    logger.info("STEP 5: REAL-TIME STRATEGY DEMO")
    logger.info("=" * 60)

    engine = RealtimeStrategyEngine(
        config=config,
        tire_model=tire_model,
    )
    
    # Try to load trained RL agent
    try:
        engine.agent.load()
        logger.info("Loaded trained RL agent")
    except Exception:
        logger.info("Using untrained RL agent (random policy)")
    
    # Simulate a live race
    race_log = engine.simulate_live_race(total_laps=57)
    
    # Show pit stop recommendations
    pit_recs = race_log[race_log["action"] > 0]
    if len(pit_recs) > 0:
        logger.info("\nPit Stop Recommendations:")
        for _, row in pit_recs.iterrows():
            logger.info(
                "  Lap %d: %s (confidence: %.0f%%)",
                row["lap"], row["action_name"], row["confidence"] * 100,
            )
            logger.info("    Reason: %s", row["explanation"])
    
    logger.info("\nRace Log: %d laps recorded", len(race_log))


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="F1 Strategy Engine")
    parser.add_argument(
        "--step", type=str, default="all",
        choices=["data", "tire", "sim", "rl", "realtime", "all"],
        help="Which pipeline step to run",
    )
    parser.add_argument("--config", type=str, default=None, help="Path to config YAML")
    parser.add_argument("--year", type=int, default=None, help="Season year")
    parser.add_argument("--gp", type=str, default=None, help="Grand Prix name")
    parser.add_argument("--episodes", type=int, default=None, help="RL training episodes")
    args = parser.parse_args()

    # Load config
    config = load_config(args.config)
    
    if args.year:
        config.setdefault("data_engine", {})["default_year"] = args.year
    if args.gp:
        config.setdefault("data_engine", {})["default_gp"] = args.gp

    logger.info("🏁 F1 Strategy Engine Starting...")
    logger.info("=" * 60)

    tire_model = None
    
    if args.step in ("data", "all"):
        model_data = run_data_pipeline(config)

        if args.step in ("tire", "all"):
            tire_model = run_tire_model(config, model_data)

    if args.step in ("sim", "all"):
        run_simulation(config, tire_model)

    if args.step in ("rl", "all"):
        rl_results = run_rl_training(config, tire_model)

    if args.step in ("realtime", "all"):
        run_realtime_demo(config, tire_model)

    logger.info("🏁 F1 Strategy Engine Complete!")


if __name__ == "__main__":
    main()
