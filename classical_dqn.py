"""
classical_dqn.py
================
Complete classical DQN for CartPole-v1.
Structured so the QNetwork class can be swapped for a PQC later
without touching anything else in this file.

Structure:
  QNetwork          — the neural net (this is the ONLY thing that changes
                      when we go quantum)
  ReplayBuffer      — experience replay storage
  DQNAgent          — epsilon-greedy policy + training logic
  train()           — full training loop with logging
  evaluate()        — clean evaluation across multiple seeds
  plot_results()    — saves reward curve to disk
"""

import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
import matplotlib.pyplot as plt
from collections import deque
from dataclasses import dataclass
from typing import List, Tuple
import os


# ─────────────────────────────────────────────
# 0.  Reproducibility helper
# ─────────────────────────────────────────────

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ─────────────────────────────────────────────
# 1.  Hyperparameters  (single source of truth)
# ─────────────────────────────────────────────

@dataclass
class Config:
    # Environment
    env_name: str        = "CartPole-v1"
    state_dim: int       = 4          # CartPole observation size
    action_dim: int      = 2          # CartPole action size (left / right)

    # Network  ← keep small so parameter-matching with PQC is realistic
    hidden_dim: int      = 64         # two hidden layers of this width
    # total trainable params ≈ 4*64 + 64*64 + 64*2 = 4,480
    # The PQC will be designed to match this count

    # Training
    lr: float            = 1e-3
    gamma: float         = 0.99       # discount factor
    batch_size: int      = 64
    max_episodes: int    = 500
    max_steps: int       = 500        # CartPole max is 500

    # Replay buffer
    buffer_size: int     = 10_000
    min_buffer: int      = 1_000      # wait before training starts

    # Epsilon-greedy exploration
    eps_start: float     = 1.0
    eps_end: float       = 0.01
    eps_decay: float     = 0.995      # multiplied each episode

    # Target network
    target_update_freq: int = 10      # episodes between target net syncs

    # Logging
    print_every: int     = 20
    solve_threshold: int = 195        # CartPole-v1 is "solved" at 195 avg


# ─────────────────────────────────────────────
# 2.  Q-Network  (the ONLY part that changes
#     when we swap in the quantum circuit)
# ─────────────────────────────────────────────

class QNetwork(nn.Module):
    """
    Simple two-hidden-layer MLP.

    Interface contract (the PQC must match this):
      forward(state: Tensor[batch, state_dim]) -> Tensor[batch, action_dim]

    That's it. The DQNAgent only calls .forward() and .parameters().
    """

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ─────────────────────────────────────────────
# 3.  Replay Buffer
# ─────────────────────────────────────────────

class ReplayBuffer:
    """
    Fixed-size circular buffer storing (s, a, r, s', done) transitions.
    Shared across all three agents (classical, hybrid, ablated) in the
    full benchmark — same buffer = same data distribution = fair comparison.
    """

    def __init__(self, capacity: int):
        self.buffer = deque(maxlen=capacity)

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int) -> Tuple:
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            torch.FloatTensor(np.array(states)),
            torch.LongTensor(actions),
            torch.FloatTensor(rewards),
            torch.FloatTensor(np.array(next_states)),
            torch.FloatTensor(dones),
        )

    def __len__(self) -> int:
        return len(self.buffer)


# ─────────────────────────────────────────────
# 4.  DQN Agent
# ─────────────────────────────────────────────

class DQNAgent:
    """
    Epsilon-greedy DQN with experience replay and a target network.

    Accepts any Q-network that satisfies the interface contract above —
    so swapping QNetwork for QuantumQNetwork later requires zero changes
    here.
    """

    def __init__(self, q_network: nn.Module, config, target_network: nn.Module = None):
        self.cfg = config
        self.device = torch.device("cpu")  # CPU is fine for ≤10 qubits

        # Online network (trained every step)
        self.q_net = q_network.to(self.device)

        # Target network — accept a pre-built copy if provided
        # (required for QuantumQNetwork which has extra __init__ args)
        # otherwise fall back to classical reconstruction for QNetwork
        if target_network is not None:
            self.target_net = target_network.to(self.device)
        else:
            self.target_net = type(q_network)(
                config.state_dim, config.action_dim, config.hidden_dim
            ).to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.q_net.parameters(), lr=config.lr)
        self.buffer = ReplayBuffer(config.buffer_size)
        self.epsilon = config.eps_start
        self.steps_done = 0

    # ── Action selection ──────────────────────

    def select_action(self, state: np.ndarray) -> int:
        """Epsilon-greedy: explore randomly or exploit the Q-network."""
        if random.random() < self.epsilon:
            return random.randint(0, self.cfg.action_dim - 1)

        with torch.no_grad():
            state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.q_net(state_t)
            return q_values.argmax(dim=1).item()

    # ── Learning step ─────────────────────────

    def learn(self) -> float:
        """
        Sample a mini-batch and perform one gradient step.
        Returns the loss value for logging.
        """
        if len(self.buffer) < self.cfg.min_buffer:
            return 0.0

        states, actions, rewards, next_states, dones = self.buffer.sample(
            self.cfg.batch_size
        )

        states      = states.to(self.device)
        actions     = actions.to(self.device)
        rewards     = rewards.to(self.device)
        next_states = next_states.to(self.device)
        dones       = dones.to(self.device)

        # Current Q-values for taken actions
        current_q = self.q_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        # Target Q-values (Bellman equation, no gradient through target net)
        with torch.no_grad():
            max_next_q = self.target_net(next_states).max(1)[0]
            target_q   = rewards + self.cfg.gamma * max_next_q * (1 - dones)

        loss = nn.MSELoss()(current_q, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        # Gradient clipping — important for stability; keep for quantum agent too
        nn.utils.clip_grad_norm_(self.q_net.parameters(), max_norm=1.0)
        self.optimizer.step()

        return loss.item()

    def decay_epsilon(self):
        self.epsilon = max(self.cfg.eps_end, self.epsilon * self.cfg.eps_decay)

    def sync_target(self):
        self.target_net.load_state_dict(self.q_net.state_dict())


# ─────────────────────────────────────────────
# 5.  Training loop
# ─────────────────────────────────────────────

def train(config: Config, seed: int = 42, verbose: bool = True) -> dict:
    """
    Full training run. Returns a results dict with episode rewards,
    losses, and epsilon history — used by plot_results() and the
    benchmark harness later.
    """
    set_seed(seed)
    env = gym.make(config.env_name)

    q_net = QNetwork(config.state_dim, config.action_dim, config.hidden_dim)
    agent = DQNAgent(q_net, config)

    if verbose:
        print(f"\n{'='*55}")
        print(f"  Classical DQN — seed {seed}")
        print(f"  Trainable parameters : {q_net.count_parameters():,}")
        print(f"  Environment          : {config.env_name}")
        print(f"{'='*55}")

    episode_rewards: List[float] = []
    episode_losses:  List[float] = []
    epsilons:        List[float] = []
    running_avg_100: List[float] = []

    for episode in range(1, config.max_episodes + 1):
        state, _ = env.reset(seed=seed + episode)
        total_reward = 0.0
        ep_losses    = []

        for step in range(config.max_steps):
            action     = agent.select_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done       = terminated or truncated

            agent.buffer.push(state, action, reward, next_state, float(done))
            loss = agent.learn()
            if loss > 0:
                ep_losses.append(loss)

            state        = next_state
            total_reward += reward
            if done:
                break

        agent.decay_epsilon()

        if episode % config.target_update_freq == 0:
            agent.sync_target()

        episode_rewards.append(total_reward)
        episode_losses.append(np.mean(ep_losses) if ep_losses else 0.0)
        epsilons.append(agent.epsilon)

        avg_100 = np.mean(episode_rewards[-100:])
        running_avg_100.append(avg_100)

        if verbose and episode % config.print_every == 0:
            print(
                f"  Ep {episode:>4} | "
                f"reward: {total_reward:>6.1f} | "
                f"avg(100): {avg_100:>6.1f} | "
                f"ε: {agent.epsilon:.3f} | "
                f"loss: {episode_losses[-1]:.4f}"
            )

        if avg_100 >= config.solve_threshold and episode >= 100:
            if verbose:
                print(f"\n  ✓ Solved at episode {episode} "
                      f"(avg reward {avg_100:.1f} ≥ {config.solve_threshold})\n")
            break

    env.close()

    return {
        "seed":              seed,
        "episode_rewards":   episode_rewards,
        "episode_losses":    episode_losses,
        "epsilons":          epsilons,
        "running_avg_100":   running_avg_100,
        "solved_at":         episode if running_avg_100[-1] >= config.solve_threshold else None,
        "final_avg":         running_avg_100[-1],
        "param_count":       q_net.count_parameters(),
        "agent":             agent,
    }


# ─────────────────────────────────────────────
# 6.  Multi-seed evaluation
# ─────────────────────────────────────────────

def evaluate(config: Config, seeds: List[int] = None, verbose: bool = True) -> dict:
    """
    Run training across multiple seeds and aggregate statistics.
    This is the benchmark harness used for paper-quality results.
    Seeds are the only thing that changes between runs.
    """
    if seeds is None:
        seeds = [0, 1, 2, 3, 4]

    all_results = []
    for seed in seeds:
        result = train(config, seed=seed, verbose=verbose)
        all_results.append(result)

    solved   = [r["solved_at"] for r in all_results if r["solved_at"] is not None]
    avg_ep   = [r["final_avg"] for r in all_results]

    summary = {
        "all_results":        all_results,
        "seeds_solved":       len(solved),
        "total_seeds":        len(seeds),
        "mean_solve_episode": float(np.mean(solved)) if solved else None,
        "std_solve_episode":  float(np.std(solved))  if solved else None,
        "mean_final_avg":     float(np.mean(avg_ep)),
        "std_final_avg":      float(np.std(avg_ep)),
        "param_count":        all_results[0]["param_count"],
    }

    if verbose:
        print(f"\n{'='*55}")
        print(f"  MULTI-SEED SUMMARY ({len(seeds)} seeds)")
        print(f"  Solved       : {summary['seeds_solved']}/{summary['total_seeds']}")
        if solved:
            print(f"  Solve ep     : {summary['mean_solve_episode']:.1f} "
                  f"± {summary['std_solve_episode']:.1f}")
        print(f"  Final avg    : {summary['mean_final_avg']:.1f} "
              f"± {summary['std_final_avg']:.1f}")
        print(f"  Parameters   : {summary['param_count']:,}")
        print(f"{'='*55}\n")

    return summary


# ─────────────────────────────────────────────
# 7.  Plotting
# ─────────────────────────────────────────────

def plot_results(summary: dict, save_path: str = "results/classical_dqn.png"):
    """
    Plots reward curve (mean ± std across seeds).
    Saves to disk — used directly in the paper figures later.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    all_rewards = [r["running_avg_100"] for r in summary["all_results"]]
    min_len = min(len(r) for r in all_rewards)
    all_rewards = np.array([r[:min_len] for r in all_rewards])

    mean_r = all_rewards.mean(axis=0)
    std_r  = all_rewards.std(axis=0)
    eps    = np.arange(1, min_len + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Left: reward curve
    ax = axes[0]
    ax.plot(eps, mean_r, color="#5c4fb5", linewidth=1.8, label="Classical DQN")
    ax.fill_between(eps, mean_r - std_r, mean_r + std_r, alpha=0.2, color="#5c4fb5")
    ax.axhline(y=195, color="gray", linestyle="--", linewidth=1, label="Solve threshold")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Avg reward (last 100 eps)")
    ax.set_title("Classical DQN — CartPole-v1")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # Right: epsilon decay
    ax2 = axes[1]
    for r in summary["all_results"]:
        ax2.plot(r["epsilons"], alpha=0.4, linewidth=1, color="#e07b4a")
    ax2.set_xlabel("Episode")
    ax2.set_ylabel("Epsilon")
    ax2.set_title("Exploration decay")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"  Plot saved → {save_path}")
    plt.close()


# ─────────────────────────────────────────────
# 8.  Entry point
# ─────────────────────────────────────────────

if __name__ == "__main__":
    cfg = Config()

    # Quick single-seed run to verify everything works
    print("Running single-seed verification...")
    result = train(cfg, seed=42, verbose=True)

    # Full multi-seed benchmark (comment out to save time during dev)
    print("\nRunning multi-seed benchmark (5 seeds)...")
    summary = evaluate(cfg, seeds=[0, 1, 2, 3, 4], verbose=True)

    # Save reward curve
    plot_results(summary, save_path="results/classical_dqn.png")

    print("Done. Check results/classical_dqn.png")