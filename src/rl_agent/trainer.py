"""
RL Training Loop and Evaluation.

Manages the DQN agent training process, including:
- Episode loop with environment interaction
- Periodic evaluation against rule-based baseline
- Training metrics logging and visualization
- Early stopping and checkpointing
"""

from typing import Dict, List, Optional, Tuple
from pathlib import Path

import numpy as np
import pandas as pd

from src.rl_agent.environment import F1RaceEnv
from src.rl_agent.dqn import DQNAgent
from src.strategy.rule_based import RuleBasedStrategy
from src.utils.logger import get_logger
from src.utils.helpers import load_config, timer_decorator

logger = get_logger("rl_trainer")


class RLTrainer:
    """
    Training manager for the DQN strategy agent.

    Handles:
    - Training loop over episodes
    - Experience collection and learning
    - Periodic evaluation vs rule-based baseline
    - Metrics tracking and early stopping
    """

    def __init__(self, config: Dict = None, tire_model=None):
        self.config = config or load_config()
        rl_cfg = self.config.get("rl_agent", {})

        self.num_episodes = rl_cfg.get("num_episodes", 5000)
        self.eval_interval = rl_cfg.get("eval_interval", 100)
        self.save_interval = rl_cfg.get("save_interval", 500)
        self.early_stop_reward = rl_cfg.get("early_stop_reward", -50)
        self.model_save_path = rl_cfg.get("model_save_path", "models/dqn_agent.pth")

        self.env = F1RaceEnv(config=self.config, tire_model=tire_model)
        self.agent = DQNAgent(config=self.config)
        self.rule_based = RuleBasedStrategy(config=self.config)

        # Training metrics
        self.episode_rewards: List[float] = []
        self.episode_lengths: List[int] = []
        self.eval_rewards: List[float] = []
        self.eval_positions: List[float] = []
        self.rb_rewards: List[float] = []
        self.rb_positions: List[float] = []
        self.epsilon_history: List[float] = []
        self.loss_history: List[float] = []

    @timer_decorator
    def train(self, num_episodes: int = None) -> Dict:
        """
        Main training loop.

        Args:
            num_episodes: Override number of training episodes

        Returns:
            Dict with training metrics and results
        """
        n_episodes = num_episodes or self.num_episodes
        logger.info("Starting RL training: %d episodes", n_episodes)

        best_avg_reward = float("-inf")
        patience_counter = 0
        patience = 500

        for episode in range(1, n_episodes + 1):
            # Run one episode
            episode_reward, episode_length, final_info = self._run_episode(
                training=True, seed=episode
            )

            self.episode_rewards.append(episode_reward)
            self.episode_lengths.append(episode_length)
            self.epsilon_history.append(self.agent.epsilon)

            # Periodic evaluation
            if episode % self.eval_interval == 0:
                eval_reward, eval_pos = self._evaluate(n_eval=10)
                rb_reward, rb_pos = self._evaluate_rule_based(n_eval=10)

                self.eval_rewards.append(eval_reward)
                self.eval_positions.append(eval_pos)
                self.rb_rewards.append(rb_reward)
                self.rb_positions.append(rb_pos)

                # Moving average of recent rewards
                recent_avg = np.mean(self.episode_rewards[-100:])

                logger.info(
                    "Episode %d/%d | Avg Reward: %.1f | Eval: %.1f (P%.1f) | "
                    "Rule-Based: %.1f (P%.1f) | ε: %.4f | Loss: %.4f",
                    episode, n_episodes,
                    recent_avg, eval_reward, eval_pos,
                    rb_reward, rb_pos,
                    self.agent.epsilon,
                    np.mean(self.agent.losses[-100:]) if self.agent.losses else 0,
                )

                # Early stopping check
                if recent_avg > best_avg_reward:
                    best_avg_reward = recent_avg
                    patience_counter = 0
                    self.agent.save(self.model_save_path)
                else:
                    patience_counter += self.eval_interval

                if patience_counter >= patience:
                    logger.info("Early stopping at episode %d", episode)
                    break

            # Periodic save
            if episode % self.save_interval == 0:
                self.agent.save(self.model_save_path)

        # Final evaluation
        final_eval, final_pos = self._evaluate(n_eval=50)
        final_rb, final_rb_pos = self._evaluate_rule_based(n_eval=50)

        results = {
            "total_episodes": len(self.episode_rewards),
            "final_eval_reward": final_eval,
            "final_eval_position": final_pos,
            "final_rb_reward": final_rb,
            "final_rb_position": final_rb_pos,
            "rl_wins": final_eval > final_rb,
            "best_avg_reward": best_avg_reward,
            "final_epsilon": self.agent.epsilon,
        }

        logger.info("=" * 60)
        logger.info("TRAINING COMPLETE")
        logger.info("  RL Agent — Avg Reward: %.1f, Avg Position: %.1f", final_eval, final_pos)
        logger.info("  Rule-Based — Avg Reward: %.1f, Avg Position: %.1f", final_rb, final_rb_pos)
        logger.info(
            "  Winner: %s",
            "RL Agent ✓" if results["rl_wins"] else "Rule-Based",
        )
        logger.info("=" * 60)

        return results

    def _run_episode(
        self, training: bool = True, seed: int = None
    ) -> Tuple[float, int, Dict]:
        """
        Run a single episode (one complete race).

        Returns:
            (total_reward, num_steps, final_info)
        """
        state = self.env.reset(seed=seed)
        total_reward = 0.0
        steps = 0
        info = {}

        while not self.env.done:
            valid_actions = self.env.get_valid_actions()
            action = self.agent.select_action(state, valid_actions, training=training)

            next_state, reward, done, info = self.env.step(action)

            if training:
                self.agent.store_transition(state, action, reward, next_state, done)
                loss = self.agent.learn()
                if loss is not None:
                    self.loss_history.append(loss)

            total_reward += reward
            state = next_state
            steps += 1

        return total_reward, steps, info

    def _evaluate(self, n_eval: int = 10) -> Tuple[float, float]:
        """
        Evaluate the RL agent without exploration.

        Returns:
            (average_reward, average_position)
        """
        rewards = []
        positions = []

        for i in range(n_eval):
            state = self.env.reset(seed=10000 + i)
            total_reward = 0.0

            while not self.env.done:
                valid_actions = self.env.get_valid_actions()
                action = self.agent.select_action(state, valid_actions, training=False)
                state, reward, done, info = self.env.step(action)
                total_reward += reward

            rewards.append(total_reward)
            positions.append(self.env.position)

        return float(np.mean(rewards)), float(np.mean(positions))

    def _evaluate_rule_based(self, n_eval: int = 10) -> Tuple[float, float]:
        """
        Evaluate the rule-based baseline strategy.

        Returns:
            (average_reward, average_position)
        """
        rewards = []
        positions = []

        for i in range(n_eval):
            state = self.env.reset(seed=10000 + i)
            total_reward = 0.0

            while not self.env.done:
                # Rule-based action
                action = self.rule_based.decide_action(
                    lap=self.env.current_lap,
                    total_laps=self.env.total_laps,
                    tire_age=self.env.tire_age,
                    tire_compound=self.env.tire_compound,
                    position=self.env.position,
                    gap_ahead=self.env.gap_ahead,
                    num_stops=self.env.num_stops,
                )
                state, reward, done, info = self.env.step(action)
                total_reward += reward

            rewards.append(total_reward)
            positions.append(self.env.position)

        return float(np.mean(rewards)), float(np.mean(positions))

    def get_training_data(self) -> pd.DataFrame:
        """
        Return training metrics as a DataFrame for plotting.
        """
        data = {
            "episode": list(range(1, len(self.episode_rewards) + 1)),
            "reward": self.episode_rewards,
            "length": self.episode_lengths,
            "epsilon": self.epsilon_history,
        }

        # Add smoothed reward
        window = min(100, len(self.episode_rewards))
        if window > 0:
            data["reward_smooth"] = pd.Series(self.episode_rewards).rolling(window).mean().tolist()

        return pd.DataFrame(data)

    def get_comparison_data(self) -> pd.DataFrame:
        """
        Return RL vs rule-based comparison data.
        """
        n = len(self.eval_rewards)
        episodes = [(i + 1) * self.eval_interval for i in range(n)]

        return pd.DataFrame({
            "episode": episodes,
            "rl_reward": self.eval_rewards,
            "rl_position": self.eval_positions,
            "rb_reward": self.rb_rewards,
            "rb_position": self.rb_positions,
        })
