"""
quantum_dqn.py
==============
Hybrid Quantum-Classical DQN for CartPole-v1.

Drop-in replacement for classical_dqn.py — the only new class is
QuantumQNetwork. Everything else (ReplayBuffer, DQNAgent, train,
evaluate, plot_results) is reused from classical_dqn.py unchanged,
which proves the swap-in modularity of the architecture.

PQC Design (Skolik et al. 2022 style):
  - 4 qubits  (one per CartPole state variable)
  - Data re-uploading: AngleEmbedding repeated at every layer
  - Hardware-efficient ansatz (HEA): Ry + Rz rotations + CNOT ring
  - L=5 layers  →  4*5*2 = 40 trainable PQC parameters
  - Classical post-processing head: 4 → 32 → 2  →  226 parameters
  - TOTAL hybrid params ≈ 266

Parameter-matched classical baseline:
  - A small MLP is also built here with ~266 params (NOT the 4610-param
    network from classical_dqn.py) for the fair per-parameter comparison
  - The 4610-param classical net from classical_dqn.py serves as the
    'full-capacity classical' upper bound in your benchmark figures

This matches the experimental design in:
  Skolik et al. (2022), Heimann et al. (2024), Kruse et al. (2025)
"""

import copy
import gymnasium as gym
import pennylane as qml
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import random
import os
from dataclasses import dataclass
from typing import List
from collections import deque

# Reuse everything except QNetwork from classical_dqn
from classical_dqn import (
    ReplayBuffer,
    DQNAgent,
    set_seed,
    plot_results,
)


# ─────────────────────────────────────────────
# 0.  Quantum config
# ─────────────────────────────────────────────

@dataclass
class QuantumConfig:
    # Environment
    env_name: str        = "CartPole-v1"
    state_dim: int       = 4
    action_dim: int      = 2

    # PQC architecture
    n_qubits: int        = 4     # one per state variable
    n_layers: int        = 5     # depth — controls expressibility
    # PQC trainable params = n_qubits * n_layers * 2 (Ry + Rz per qubit per layer)
    # = 4 * 5 * 2 = 40

    # Classical post-processing head (sits after PQC measurement)
    head_hidden: int     = 32
    # head params: (4*32 + 32) + (32*2 + 2) = 160 + 66 = 226 (without bias)
    # with bias:   (4*32+32)   + (32*2+2)  = same

    # Training
    lr: float            = 1e-3
    gamma: float         = 0.99
    # batch_size is smaller than classical (64) because each sample in the
    # batch requires individual PQC execution via parameter-shift.
    # 16 samples × 40 params × 2 shift evals = 1,280 circuit calls per step.
    # 64 samples would be 5,120 — too slow on CPU.
    batch_size: int      = 16
    max_episodes: int    = 500
    max_steps: int       = 500
    buffer_size: int     = 10_000
    min_buffer: int      = 200    # lower to match smaller batch
    eps_start: float     = 1.0
    eps_end: float       = 0.01
    eps_decay: float     = 0.995
    target_update_freq: int = 10
    print_every: int     = 20
    solve_threshold: int = 195

    # Device
    device_name: str     = "lightning.qubit"   # fast C++ simulator


# ─────────────────────────────────────────────
# 1.  PQC circuit definition
# ─────────────────────────────────────────────

def make_circuit(n_qubits: int, n_layers: int, device_name: str):
    """
    Builds and returns a PennyLane QNode.

    Circuit structure per layer (Hardware-Efficient Ansatz + data re-uploading):
      1. AngleEmbedding  — encodes 4 state values as Ry rotation angles
                           (data re-uploading: this repeats every layer,
                            giving the circuit more expressive power)
      2. Ry + Rz         — trainable single-qubit rotations
      3. CNOT ring       — entangling block:
                           q0→q1, q1→q2, q2→q3, q3→q0

    Measurement: PauliZ expectation on each qubit → 4 real values in [-1,1]
    These 4 values feed into the classical post-processing head.

    Ablated version (Gap 3): removing the CNOT ring gives the
    product-state (no entanglement) circuit for comparison.
    """
    dev = qml.device(device_name, wires=n_qubits)

    @qml.qnode(dev, interface="torch", diff_method="parameter-shift")
    def circuit(inputs, weights):
        """
        inputs  : Tensor[n_qubits]         — normalised state values
        weights : Tensor[n_layers, n_qubits, 2]  — [layer, qubit, (Ry,Rz)]
        returns : list of n_qubits expectation values
        """
        for layer in range(n_layers):
            # ── Data re-uploading: embed state at every layer ──
            qml.AngleEmbedding(inputs, wires=range(n_qubits), rotation="Y")

            # ── Trainable rotations ──
            for qubit in range(n_qubits):
                qml.RY(weights[layer, qubit, 0], wires=qubit)
                qml.RZ(weights[layer, qubit, 1], wires=qubit)

            # ── Entangling block: CNOT ring ──
            # Remove this block for the ablated circuit (Gap 3)
            for qubit in range(n_qubits):
                qml.CNOT(wires=[qubit, (qubit + 1) % n_qubits])

        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

    return circuit


def make_ablated_circuit(n_qubits: int, n_layers: int, device_name: str):
    """
    Identical to make_circuit but with CNOT entangling block removed.
    Used for Gap 3 — entanglement ablation study.
    Qubits evolve independently (product state throughout).
    """
    dev = qml.device(device_name, wires=n_qubits)

    @qml.qnode(dev, interface="torch", diff_method="parameter-shift")
    def circuit(inputs, weights):
        for layer in range(n_layers):
            qml.AngleEmbedding(inputs, wires=range(n_qubits), rotation="Y")
            for qubit in range(n_qubits):
                qml.RY(weights[layer, qubit, 0], wires=qubit)
                qml.RZ(weights[layer, qubit, 1], wires=qubit)
            # ── CNOT ring intentionally omitted ──
        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

    return circuit


# ─────────────────────────────────────────────
# 2.  Quantum Q-Network
# ─────────────────────────────────────────────

class QuantumQNetwork(nn.Module):
    """
    Hybrid quantum-classical Q-network.

    Satisfies the same interface contract as classical_dqn.QNetwork:
      forward(state: Tensor[batch, state_dim]) -> Tensor[batch, action_dim]

    Internal flow:
      state [batch, 4]
        ↓  normalise to [-π, π]
        ↓  PQC circuit  (4 qubits, L layers)
        ↓  expectation values [batch, 4]
        ↓  classical head  (4 → head_hidden → 2)
      Q-values [batch, 2]

    Parameters:
      - PQC weights  : n_layers × n_qubits × 2  (Ry + Rz per qubit per layer)
      - Classical head: linear layers
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        n_qubits: int,
        n_layers: int,
        head_hidden: int,
        device_name: str = "lightning.qubit",
        ablated: bool = False,          # True → no entanglement (Gap 3)
    ):
        super().__init__()

        self.n_qubits    = n_qubits
        self.n_layers    = n_layers
        self.ablated     = ablated

        # ── PQC ──────────────────────────────
        if ablated:
            circuit = make_ablated_circuit(n_qubits, n_layers, device_name)
        else:
            circuit = make_circuit(n_qubits, n_layers, device_name)

        # Weight shape: [n_layers, n_qubits, 2]  (Ry, Rz per qubit per layer)
        weight_shapes = {"weights": (n_layers, n_qubits, 2)}

        # TorchLayer wraps the QNode so it behaves like nn.Linear
        # — gradients flow through via parameter-shift rule automatically
        self.pqc = qml.qnn.TorchLayer(circuit, weight_shapes)

        # ── Input normalisation ───────────────
        # CartPole states have different scales; normalise to [-1, 1]
        # so AngleEmbedding maps to meaningful rotation angles in [-π, π]
        # Ranges: pos~[-2.4,2.4], vel~[-inf,inf], angle~[-0.21,0.21], vel~[-inf,inf]
        # We clip-normalise using practical observed ranges
        self.register_buffer(
            "state_scale",
            torch.tensor([2.4, 4.0, 0.21, 4.0], dtype=torch.float32),
        )

        # ── Classical post-processing head ────
        self.head = nn.Sequential(
            nn.Linear(n_qubits, head_hidden),
            nn.Tanh(),                  # Tanh suits the [-1,1] PQC output range
            nn.Linear(head_hidden, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Normalise state to [-1, 1] then scale to [-π, π]
        x_norm = torch.clamp(x / self.state_scale, -1.0, 1.0) * torch.pi

        # ── Per-sample PQC execution ──────────────────────────────────
        # IMPORTANT: parameter-shift gradient requires 2 circuit evaluations
        # per trainable parameter. Running a batch of 64 through the PQC at
        # once would mean 64 × 40 × 2 = 5,120 circuit calls per grad step.
        # Instead we run each sample individually and stack the results.
        # This keeps each grad step at 40 × 2 = 80 circuit calls — manageable.
        #
        # During inference (no_grad) this loop is fast since no gradient
        # tape is built. During training only the learn() batch incurs cost.
        if x_norm.dim() == 1:
            # Single sample (action selection) — direct call
            pqc_out = self.pqc(x_norm).unsqueeze(0)    # [1, n_qubits]
        else:
            # Batch — process each sample individually and stack
            pqc_out = torch.stack(
                [self.pqc(x_norm[i]) for i in range(x_norm.shape[0])]
            )                                           # [batch, n_qubits]

        # Classical head → Q-values
        return self.head(pqc_out)                       # [batch, action_dim]

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def pqc_parameter_count(self) -> int:
        """PQC-only parameter count (excludes classical head)."""
        return self.n_layers * self.n_qubits * 2


# ─────────────────────────────────────────────
# 3.  Parameter-matched classical baseline
# ─────────────────────────────────────────────

class SmallQNetwork(nn.Module):
    """
    Small classical MLP matched to the hybrid agent's total parameter count.
    Used for the 'fair' per-parameter comparison.

    Note: classical_dqn.QNetwork (4610 params) serves as the
    'full-capacity classical' upper bound. This smaller net
    (matched to ~hybrid param count) is the fair comparison.
    """

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def make_matched_classical(cfg: QuantumConfig) -> SmallQNetwork:
    """
    Build a classical MLP whose parameter count is as close as possible
    to the hybrid quantum agent's total parameter count.
    Iterates over hidden sizes to find the best match.
    """
    # First build the quantum net to get its param count
    q_net = QuantumQNetwork(
        cfg.state_dim, cfg.action_dim, cfg.n_qubits,
        cfg.n_layers, cfg.head_hidden, cfg.device_name,
    )
    target = q_net.count_parameters()

    best_h, best_diff = 1, float("inf")
    for h in range(1, 512):
        # state_dim*h + h + h*action_dim + action_dim
        params = (cfg.state_dim * h + h) + (h * cfg.action_dim + cfg.action_dim)
        diff = abs(params - target)
        if diff < best_diff:
            best_diff, best_h = diff, h

    matched = SmallQNetwork(cfg.state_dim, cfg.action_dim, best_h)
    print(f"  Quantum params        : {target}")
    print(f"  Matched classical h   : {best_h}  ({matched.count_parameters()} params)")
    return matched


# ─────────────────────────────────────────────
# 4.  Training loop (quantum-aware)
# ─────────────────────────────────────────────

def train_quantum(
    cfg: QuantumConfig,
    seed: int = 42,
    ablated: bool = False,
    verbose: bool = True,
) -> dict:
    """
    Training loop for the hybrid quantum agent.
    ablated=True → uses the no-entanglement circuit (Gap 3 experiment).
    """
    set_seed(seed)
    env = gym.make(cfg.env_name)

    q_net = QuantumQNetwork(
        cfg.state_dim, cfg.action_dim, cfg.n_qubits,
        cfg.n_layers, cfg.head_hidden, cfg.device_name,
        ablated=ablated,
    )

    label = "Ablated (no entanglement)" if ablated else "Hybrid Quantum-Classical"

    if verbose:
        print(f"\n{'='*58}")
        print(f"  {label} DQN — seed {seed}")
        print(f"  PQC params (circuit)  : {q_net.pqc_parameter_count()}")
        print(f"  Total trainable params: {q_net.count_parameters():,}")
        print(f"  Qubits / Layers       : {cfg.n_qubits} / {cfg.n_layers}")
        print(f"  Entanglement          : {'OFF (ablated)' if ablated else 'ON  (CNOT ring)'}")
        print(f"{'='*58}")

    # Build a fresh target network with identical architecture.
    # We cannot deepcopy QuantumQNetwork because lightning.qubit's C++
    # device object is not picklable. Instead: construct fresh, then
    # sync weights via load_state_dict (tensors only — always picklable).
    target_net = QuantumQNetwork(
        cfg.state_dim, cfg.action_dim, cfg.n_qubits,
        cfg.n_layers, cfg.head_hidden, cfg.device_name,
        ablated=ablated,
    )
    target_net.load_state_dict(q_net.state_dict())

    # Reuse DQNAgent — it only calls .forward() and .parameters()
    # so it works identically with QuantumQNetwork
    agent = DQNAgent(q_net, cfg, target_network=target_net)

    episode_rewards, episode_losses = [], []
    epsilons, running_avg_100 = [], []

    for episode in range(1, cfg.max_episodes + 1):
        state, _ = env.reset(seed=seed + episode)
        total_reward, ep_losses = 0.0, []

        for _ in range(cfg.max_steps):
            action = agent.select_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            agent.buffer.push(state, action, reward, next_state, float(done))
            loss = agent.learn()
            if loss > 0:
                ep_losses.append(loss)

            state = next_state
            total_reward += reward
            if done:
                break

        agent.decay_epsilon()
        if episode % cfg.target_update_freq == 0:
            agent.sync_target()

        episode_rewards.append(total_reward)
        episode_losses.append(np.mean(ep_losses) if ep_losses else 0.0)
        epsilons.append(agent.epsilon)

        avg_100 = np.mean(episode_rewards[-100:])
        running_avg_100.append(avg_100)

        if verbose and episode % cfg.print_every == 0:
            print(
                f"  Ep {episode:>4} | "
                f"reward: {total_reward:>6.1f} | "
                f"avg(100): {avg_100:>6.1f} | "
                f"ε: {agent.epsilon:.3f} | "
                f"loss: {episode_losses[-1]:.4f}"
            )

        if avg_100 >= cfg.solve_threshold and episode >= 100:
            if verbose:
                print(f"\n  ✓ Solved at episode {episode} "
                      f"(avg {avg_100:.1f})\n")
            break

    env.close()

    return {
        "seed":              seed,
        "ablated":           ablated,
        "episode_rewards":   episode_rewards,
        "episode_losses":    episode_losses,
        "epsilons":          epsilons,
        "running_avg_100":   running_avg_100,
        "solved_at":         episode if running_avg_100[-1] >= cfg.solve_threshold else None,
        "final_avg":         running_avg_100[-1],
        "param_count":       q_net.count_parameters(),
        "pqc_param_count":   q_net.pqc_parameter_count(),
        "agent":             agent,
    }


def evaluate_quantum(
    cfg: QuantumConfig,
    seeds: list = None,
    ablated: bool = False,
    verbose: bool = True,
) -> dict:
    """Multi-seed benchmark for the quantum agent."""
    if seeds is None:
        seeds = [0, 1, 2, 3, 4]

    all_results = []
    for seed in seeds:
        result = train_quantum(cfg, seed=seed, ablated=ablated, verbose=verbose)
        all_results.append(result)

    solved   = [r["solved_at"] for r in all_results if r["solved_at"] is not None]
    avg_ep   = [r["final_avg"] for r in all_results]
    label    = "Ablated" if ablated else "Hybrid Quantum"

    summary = {
        "label":              label,
        "all_results":        all_results,
        "seeds_solved":       len(solved),
        "total_seeds":        len(seeds),
        "mean_solve_episode": float(np.mean(solved)) if solved else None,
        "std_solve_episode":  float(np.std(solved))  if solved else None,
        "mean_final_avg":     float(np.mean(avg_ep)),
        "std_final_avg":      float(np.std(avg_ep)),
        "param_count":        all_results[0]["param_count"],
        "pqc_param_count":    all_results[0]["pqc_param_count"],
    }

    if verbose:
        print(f"\n{'='*58}")
        print(f"  MULTI-SEED SUMMARY — {label} ({len(seeds)} seeds)")
        print(f"  Solved         : {summary['seeds_solved']}/{summary['total_seeds']}")
        if solved:
            print(f"  Solve episode  : {summary['mean_solve_episode']:.1f} "
                  f"± {summary['std_solve_episode']:.1f}")
        print(f"  Final avg      : {summary['mean_final_avg']:.1f} "
              f"± {summary['std_final_avg']:.1f}")
        print(f"  PQC params     : {summary['pqc_param_count']}")
        print(f"  Total params   : {summary['param_count']:,}")
        print(f"{'='*58}\n")

    return summary


# ─────────────────────────────────────────────
# 5.  Benchmark comparison plot
# ─────────────────────────────────────────────

def plot_comparison(summaries: dict, save_path: str = "results/quantum_vs_classical.png"):
    """
    Plots reward curves for all agents side by side.
    summaries: dict of label -> summary dict
    e.g. {"Hybrid Quantum": q_summary, "Classical (matched)": c_summary}
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    colors = {
        "Hybrid Quantum":       "#5c4fb5",
        "Ablated (no entangle)":"#e07b4a",
        "Classical (matched)":  "#2a9d8f",
        "Classical (full)":     "#888888",
    }

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: reward curves
    ax = axes[0]
    for label, summary in summaries.items():
        all_rewards = [r["running_avg_100"] for r in summary["all_results"]]
        min_len = min(len(r) for r in all_rewards)
        arr = np.array([r[:min_len] for r in all_rewards])
        mean_r, std_r = arr.mean(0), arr.std(0)
        eps = np.arange(1, min_len + 1)
        col = colors.get(label, "#333333")
        ax.plot(eps, mean_r, label=label, color=col, linewidth=1.8)
        ax.fill_between(eps, mean_r - std_r, mean_r + std_r, alpha=0.15, color=col)

    ax.axhline(y=195, color="gray", linestyle="--", linewidth=1, label="Solve threshold")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Avg reward (last 100 eps)")
    ax.set_title("Reward convergence comparison")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Right: parameter count comparison bar chart
    ax2 = axes[1]
    labels  = list(summaries.keys())
    params  = [s["param_count"] for s in summaries.values()]
    bar_colors = [colors.get(l, "#333333") for l in labels]
    bars = ax2.bar(labels, params, color=bar_colors, alpha=0.8, edgecolor="white")
    for bar, p in zip(bars, params):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 5,
            str(p), ha="center", va="bottom", fontsize=9
        )
    ax2.set_ylabel("Trainable parameters")
    ax2.set_title("Parameter count (lower = more efficient)")
    ax2.tick_params(axis="x", rotation=15)
    ax2.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"  Comparison plot saved → {save_path}")
    plt.close()


# ─────────────────────────────────────────────
# 6.  Entry point
# ─────────────────────────────────────────────

if __name__ == "__main__":
    cfg = QuantumConfig()

    # ── Step 1: verify quantum agent builds and runs ──
    print("Building QuantumQNetwork...")
    q_net = QuantumQNetwork(
        cfg.state_dim, cfg.action_dim, cfg.n_qubits,
        cfg.n_layers, cfg.head_hidden, cfg.device_name,
    )
    print(f"  Total params   : {q_net.count_parameters():,}")
    print(f"  PQC params     : {q_net.pqc_parameter_count()}")

    # Quick forward pass test
    dummy = torch.randn(4, cfg.state_dim)
    out   = q_net(dummy)
    print(f"  Forward pass   : input {list(dummy.shape)} → output {list(out.shape)}")
    print("  QuantumQNetwork OK\n")

    # ── Step 2: short training run (verify training works) ──
    print("Running 80-episode verification...")
    cfg_test = QuantumConfig()
    cfg_test.max_episodes = 80
    cfg_test.print_every  = 20
    result = train_quantum(cfg_test, seed=42, verbose=True)
    print(f"  Reward at ep 80: {result['episode_rewards'][-1]:.1f}")
    print(f"  Final avg(100) : {result['final_avg']:.1f}")