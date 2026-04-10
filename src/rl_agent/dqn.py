"""
Deep Q-Network (DQN) Agent for F1 Strategy.

Implements:
- Dueling DQN architecture (separate value/advantage streams)
- Double DQN (decoupled action selection & evaluation)
- Soft target network updates
- Epsilon-greedy exploration with decay
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from pathlib import Path

from src.rl_agent.replay_buffer import ReplayBuffer
from src.utils.logger import get_logger
from src.utils.helpers import load_config

logger = get_logger("dqn")


class DQNNetwork(nn.Module):
    """
    Dueling DQN neural network.

    Architecture:
        Shared: [state_dim] → 128 → 128
        Value stream: 128 → 64 → 1
        Advantage stream: 128 → 64 → action_dim

    Q(s,a) = V(s) + A(s,a) - mean(A(s,:))
    """

    def __init__(self, state_dim: int = 8, action_dim: int = 4, hidden: List[int] = None):
        super().__init__()

        if hidden is None:
            hidden = [128, 128, 64]

        # Shared feature extraction
        self.shared = nn.Sequential(
            nn.Linear(state_dim, hidden[0]),
            nn.ReLU(),
            nn.BatchNorm1d(hidden[0]),
            nn.Linear(hidden[0], hidden[1]),
            nn.ReLU(),
            nn.BatchNorm1d(hidden[1]),
        )

        # Value stream
        self.value_stream = nn.Sequential(
            nn.Linear(hidden[1], hidden[2]),
            nn.ReLU(),
            nn.Linear(hidden[2], 1),
        )

        # Advantage stream
        self.advantage_stream = nn.Sequential(
            nn.Linear(hidden[1], hidden[2]),
            nn.ReLU(),
            nn.Linear(hidden[2], action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with dueling architecture.

        Q(s,a) = V(s) + (A(s,a) - mean(A(s,:)))
        """
        features = self.shared(x)
        value = self.value_stream(features)
        advantage = self.advantage_stream(features)

        # Dueling combine
        q_values = value + (advantage - advantage.mean(dim=-1, keepdim=True))
        return q_values


class DQNAgent:
    """
    Deep Q-Network agent for F1 pit strategy optimization.

    Features:
    - Dueling DQN architecture
    - Double DQN action evaluation
    - Epsilon-greedy exploration with exponential decay
    - Soft target network updates (Polyak averaging)
    - Experience replay
    """

    def __init__(self, config: Dict = None):
        self.config = config or load_config()
        rl_cfg = self.config.get("rl_agent", {})

        self.state_dim = rl_cfg.get("state_dim", 8)
        self.action_dim = rl_cfg.get("action_dim", 4)
        hidden = rl_cfg.get("hidden_layers", [128, 128, 64])

        self.lr = rl_cfg.get("learning_rate", 0.001)
        self.gamma = rl_cfg.get("gamma", 0.99)
        self.epsilon = rl_cfg.get("epsilon_start", 1.0)
        self.epsilon_min = rl_cfg.get("epsilon_end", 0.01)
        self.epsilon_decay = rl_cfg.get("epsilon_decay", 0.9995)
        self.tau = rl_cfg.get("target_update_tau", 0.005)
        self.batch_size = rl_cfg.get("batch_size", 64)
        self.buffer_size = rl_cfg.get("replay_buffer_size", 100000)

        # Device selection
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info("DQN Agent using device: %s", self.device)

        # Networks
        self.policy_net = DQNNetwork(self.state_dim, self.action_dim, hidden).to(self.device)
        self.target_net = DQNNetwork(self.state_dim, self.action_dim, hidden).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        # Optimizer
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=self.lr)

        # Replay buffer
        self.replay_buffer = ReplayBuffer(capacity=self.buffer_size)

        # Training stats
        self.train_step = 0
        self.losses = []

    def select_action(
        self,
        state: np.ndarray,
        valid_actions: List[int] = None,
        training: bool = True,
    ) -> int:
        """
        Select action using epsilon-greedy policy.

        Args:
            state: Current state observation
            valid_actions: List of valid action indices
            training: Whether we're in training mode

        Returns:
            Selected action index
        """
        if valid_actions is None:
            valid_actions = list(range(self.action_dim))

        # Epsilon-greedy
        if training and np.random.random() < self.epsilon:
            return np.random.choice(valid_actions)

        # Exploit: select best Q-value action
        self.policy_net.eval()
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.policy_net(state_tensor).cpu().numpy()[0]

        # Mask invalid actions
        masked_q = np.full(self.action_dim, -np.inf)
        for a in valid_actions:
            masked_q[a] = q_values[a]

        return int(np.argmax(masked_q))

    def learn(self) -> Optional[float]:
        """
        Sample batch from replay buffer and perform one gradient step.

        Uses Double DQN: policy_net selects action, target_net evaluates.

        Returns:
            Loss value, or None if buffer not ready
        """
        if not self.replay_buffer.is_ready(self.batch_size):
            return None

        # Sample batch
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(
            self.batch_size
        )

        states_t = torch.FloatTensor(states).to(self.device)
        actions_t = torch.LongTensor(actions).to(self.device)
        rewards_t = torch.FloatTensor(rewards).to(self.device)
        next_states_t = torch.FloatTensor(next_states).to(self.device)
        dones_t = torch.FloatTensor(dones).to(self.device)

        # Current Q values
        self.policy_net.train()
        current_q = self.policy_net(states_t).gather(1, actions_t.unsqueeze(1)).squeeze(1)

        # Double DQN: policy net selects action, target net evaluates
        with torch.no_grad():
            # Action selection from policy network
            next_actions = self.policy_net(next_states_t).argmax(dim=1)
            # Action evaluation from target network
            next_q = self.target_net(next_states_t).gather(
                1, next_actions.unsqueeze(1)
            ).squeeze(1)
            target_q = rewards_t + self.gamma * next_q * (1 - dones_t)

        # Huber loss (smooth L1) — more robust than MSE
        loss = F.smooth_l1_loss(current_q, target_q)

        # Gradient step
        self.optimizer.zero_grad()
        loss.backward()
        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=10.0)
        self.optimizer.step()

        # Soft update target network
        self._soft_update()

        # Decay epsilon
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

        self.train_step += 1
        loss_val = loss.item()
        self.losses.append(loss_val)

        return loss_val

    def _soft_update(self) -> None:
        """Polyak averaging: θ_target ← τ·θ_policy + (1-τ)·θ_target"""
        for target_param, policy_param in zip(
            self.target_net.parameters(), self.policy_net.parameters()
        ):
            target_param.data.copy_(
                self.tau * policy_param.data + (1 - self.tau) * target_param.data
            )

    def store_transition(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        """Store a transition in the replay buffer."""
        self.replay_buffer.push(state, action, reward, next_state, done)

    def get_q_values(self, state: np.ndarray) -> np.ndarray:
        """Get Q-values for all actions given a state."""
        self.policy_net.eval()
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.policy_net(state_tensor).cpu().numpy()[0]
        return q_values

    def get_action_probabilities(self, state: np.ndarray) -> np.ndarray:
        """Convert Q-values to action probabilities via softmax."""
        q_values = self.get_q_values(state)
        # Temperature-scaled softmax
        temperature = max(0.1, self.epsilon * 2)
        scaled = q_values / temperature
        exp_q = np.exp(scaled - np.max(scaled))
        return exp_q / exp_q.sum()

    def save(self, path: str = None) -> None:
        """Save agent state to disk."""
        if path is None:
            path = self.config.get("rl_agent", {}).get(
                "model_save_path", "models/dqn_agent.pth"
            )
        Path(path).parent.mkdir(parents=True, exist_ok=True)

        torch.save({
            "policy_net": self.policy_net.state_dict(),
            "target_net": self.target_net.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "epsilon": self.epsilon,
            "train_step": self.train_step,
            "losses": self.losses[-1000:],  # Keep recent losses
        }, path)
        logger.info("Agent saved to %s (step %d, ε=%.4f)", path, self.train_step, self.epsilon)

    def load(self, path: str = None) -> None:
        """Load agent state from disk."""
        if path is None:
            path = self.config.get("rl_agent", {}).get(
                "model_save_path", "models/dqn_agent.pth"
            )

        if not Path(path).exists():
            logger.warning("No saved model found at %s", path)
            return

        checkpoint = torch.load(path, map_location=self.device)
        self.policy_net.load_state_dict(checkpoint["policy_net"])
        self.target_net.load_state_dict(checkpoint["target_net"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.epsilon = checkpoint.get("epsilon", self.epsilon_min)
        self.train_step = checkpoint.get("train_step", 0)
        self.losses = checkpoint.get("losses", [])
        logger.info("Agent loaded from %s (step %d, ε=%.4f)", path, self.train_step, self.epsilon)
