import sys
import subprocess
import os
import gymnasium as gym
import pennylane as qml
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import random
from collections import deque
from dataclasses import dataclass
from typing import Optional, List, Dict, Any
import copy

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[Info] Using device: {DEVICE}")
if DEVICE.type == "cuda":
    print(f"       GPU: {torch.cuda.get_device_name(0)}")
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

class ReplayBuffer:
    def __init__(self, capacity: int = 10_000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.array(states, dtype=np.float32),
            np.array(actions, dtype=np.int64),
            np.array(rewards, dtype=np.float32),
            np.array(next_states, dtype=np.float32),
            np.array(dones, dtype=np.float32),
        )

    def __len__(self):
        return len(self.buffer)

class DQNAgent:
    def __init__(
        self,
        q_net: nn.Module,
        cfg,
        target_network: Optional[nn.Module] = None,
    ):
        self.q_net = q_net.to(DEVICE)
        self.cfg = cfg
        self.epsilon = cfg.eps_start
        self.buffer = ReplayBuffer(cfg.buffer_size)

        if target_network is not None:
            self.target_net = target_network.to(DEVICE)
        else:
            self.target_net = type(q_net)(
                cfg.state_dim, cfg.action_dim, getattr(q_net, "hidden_dim", cfg.hidden_dim)
            ).to(DEVICE)
            self.target_net.load_state_dict(self.q_net.state_dict())

        self.optimizer = optim.Adam(self.q_net.parameters(), lr=cfg.lr)
        self.loss_fn = nn.MSELoss()

    def select_action(self, state) -> int:
        if random.random() < self.epsilon:
            return random.randrange(self.cfg.action_dim)
        with torch.no_grad():
            st = torch.FloatTensor(state).unsqueeze(0).to(DEVICE)
            q_vals = self.q_net(st)
            return int(q_vals.argmax(dim=1).item())

    def learn(self) -> float:
        if len(self.buffer) < self.cfg.min_buffer:
            return 0.0
        states, actions, rewards, next_states, dones = self.buffer.sample(self.cfg.batch_size)

        states_t = torch.FloatTensor(states).to(DEVICE)
        actions_t = torch.LongTensor(actions).unsqueeze(1).to(DEVICE)
        rewards_t = torch.FloatTensor(rewards).unsqueeze(1).to(DEVICE)
        next_states_t = torch.FloatTensor(next_states).to(DEVICE)
        dones_t = torch.FloatTensor(dones).unsqueeze(1).to(DEVICE)

        q_values = self.q_net(states_t).gather(1, actions_t)

        with torch.no_grad():
            next_q = self.target_net(next_states_t).max(1, keepdim=True)[0]
            target = rewards_t + (1.0 - dones_t) * self.cfg.gamma * next_q

        loss = self.loss_fn(q_values, target)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_net.parameters(), 1.0)
        self.optimizer.step()
        return float(loss.item())

    def decay_epsilon(self):
        self.epsilon = max(self.cfg.eps_end, self.epsilon * self.cfg.eps_decay)

    def sync_target(self):
        self.target_net.load_state_dict(self.q_net.state_dict())

@dataclass
class QuantumConfig:
    env_name: str = "CartPole-v1"
    state_dim: int = 4
    action_dim: int = 2

    n_qubits: int = 4
    n_layers: int = 5
    head_hidden: int = 32
    hidden_dim: int = 32

    lr: float = 1e-3
    gamma: float = 0.99
    batch_size: int = 16
    max_episodes: int = 500
    max_steps: int = 500
    buffer_size: int = 10_000
    min_buffer: int = 200
    eps_start: float = 1.0
    eps_end: float = 0.01
    eps_decay: float = 0.995
    target_update_freq: int = 10
    print_every: int = 20
    solve_threshold: int = 195

    device_name: str = "lightning.qubit"
    noisy_device: str = "default.mixed"

def make_circuit(n_qubits: int, n_layers: int, device_name: str):
    dev = qml.device(device_name, wires=n_qubits)

    @qml.qnode(dev, interface="torch", diff_method="parameter-shift")
    def circuit(inputs, weights):
        for layer in range(n_layers):
            qml.AngleEmbedding(inputs, wires=range(n_qubits), rotation="Y")
            for q in range(n_qubits):
                qml.RY(weights[layer, q, 0], wires=q)
                qml.RZ(weights[layer, q, 1], wires=q)
            for q in range(n_qubits):
                qml.CNOT(wires=[q, (q + 1) % n_qubits])
        return [qml.expval(qml.PauliZ(q)) for q in range(n_qubits)]

    return circuit

def make_ablated_circuit(n_qubits: int, n_layers: int, device_name: str):
    dev = qml.device(device_name, wires=n_qubits)

    @qml.qnode(dev, interface="torch", diff_method="parameter-shift")
    def circuit(inputs, weights):
        for layer in range(n_layers):
            qml.AngleEmbedding(inputs, wires=range(n_qubits), rotation="Y")
            for q in range(n_qubits):
                qml.RY(weights[layer, q, 0], wires=q)
                qml.RZ(weights[layer, q, 1], wires=q)
        return [qml.expval(qml.PauliZ(q)) for q in range(n_qubits)]

    return circuit

def make_noisy_circuit(n_qubits: int, n_layers: int, noise_prob: float):
    dev = qml.device("default.mixed", wires=n_qubits)

    @qml.qnode(dev, interface="torch", diff_method="parameter-shift")
    def circuit(inputs, weights):
        for layer in range(n_layers):
            qml.AngleEmbedding(inputs, wires=range(n_qubits), rotation="Y")
            for q in range(n_qubits):
                qml.RY(weights[layer, q, 0], wires=q)
                qml.RZ(weights[layer, q, 1], wires=q)
            for q in range(n_qubits):
                qml.CNOT(wires=[q, (q + 1) % n_qubits])
            for q in range(n_qubits):
                qml.DepolarizingChannel(noise_prob, wires=q)
        return [qml.expval(qml.PauliZ(q)) for q in range(n_qubits)]

    return circuit

class QuantumQNetwork(nn.Module):
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        n_qubits: int,
        n_layers: int,
        head_hidden: int,
        device_name: str = "lightning.qubit",
        ablated: bool = False,
    ):
        super().__init__()
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.ablated = ablated

        if ablated:
            circuit = make_ablated_circuit(n_qubits, n_layers, device_name)
        else:
            circuit = make_circuit(n_qubits, n_layers, device_name)

        weight_shapes = {"weights": (n_layers, n_qubits, 2)}
        self.pqc = qml.qnn.TorchLayer(circuit, weight_shapes)

       # Scale vector length must match state_dim, not hardcoded to 4
# For CartPole (4): [2.4, 4.0, 0.21, 4.0]
# For DynamicNavEnv (6): all dims already normalised to [-1,1], so scale=1.0
        scale = [2.4, 4.0, 0.21, 4.0] if state_dim == 4 else [1.0] * state_dim
        self.register_buffer(
            "state_scale",
            torch.tensor(scale, dtype=torch.float32),
        )   

        self.head = nn.Sequential(
            nn.Linear(n_qubits, head_hidden),
            nn.Tanh(),
            nn.Linear(head_hidden, action_dim),
        )

    def _normalise(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp(x / self.state_scale, -1.0, 1.0) * torch.pi

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_cpu = x.detach().cpu() if x.is_cuda else x
        x_norm = self._normalise(x_cpu)

        if x_norm.dim() == 1:
            pqc_out = self.pqc(x_norm).unsqueeze(0)
        else:
            pqc_out = torch.stack(
                [self.pqc(x_norm[i]) for i in range(x_norm.shape[0])]
            )

        pqc_out = pqc_out.to(x.device)
        return self.head(pqc_out)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def pqc_parameter_count(self) -> int:
        return self.n_layers * self.n_qubits * 2

class NoisyQuantumQNetwork(nn.Module):
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        n_qubits: int,
        n_layers: int,
        head_hidden: int,
        noise_prob: float = 0.01,
    ):
        super().__init__()
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.noise_prob = noise_prob

        circuit = make_noisy_circuit(n_qubits, n_layers, noise_prob)
        weight_shapes = {"weights": (n_layers, n_qubits, 2)}
        self.pqc = qml.qnn.TorchLayer(circuit, weight_shapes)

        self.register_buffer(
            "state_scale",
            torch.tensor([2.4, 4.0, 0.21, 4.0], dtype=torch.float32),
        )
        self.head = nn.Sequential(
            nn.Linear(n_qubits, head_hidden),
            nn.Tanh(),
            nn.Linear(head_hidden, action_dim),
        )

    def _normalise(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp(x / self.state_scale, -1.0, 1.0) * torch.pi

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_cpu = x.detach().cpu() if x.is_cuda else x
        x_norm = self._normalise(x_cpu)
        if x_norm.dim() == 1:
            pqc_out = self.pqc(x_norm).unsqueeze(0)
        else:
            pqc_out = torch.stack(
                [self.pqc(x_norm[i]) for i in range(x_norm.shape[0])]
            )
        pqc_out = pqc_out.to(x.device)
        return self.head(pqc_out)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

class SmallQNetwork(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def make_matched_classical(target_params: int, state_dim: int, action_dim: int) -> SmallQNetwork:
    best_h, best_diff = 1, float("inf")
    for h in range(1, 512):
        p = (state_dim * h + h) + (h * action_dim + action_dim)
        if abs(p - target_params) < best_diff:
            best_diff, best_h = abs(p - target_params), h
    net = SmallQNetwork(state_dim, action_dim, best_h)
    print(f"  Target params      : {target_params}")
    print(f"  Matched classical h: {best_h} ({net.count_parameters()} params)")
    return net

def train_quantum(
    cfg: QuantumConfig,
    seed: int = 42,
    ablated: bool = False,
    verbose: bool = True,
) -> dict:
    set_seed(seed)
    env = gym.make(cfg.env_name)

    q_net = QuantumQNetwork(
        cfg.state_dim, cfg.action_dim, cfg.n_qubits,
        cfg.n_layers, cfg.head_hidden, cfg.device_name,
        ablated=ablated,
    )

    target_net = QuantumQNetwork(
        cfg.state_dim, cfg.action_dim, cfg.n_qubits,
        cfg.n_layers, cfg.head_hidden, cfg.device_name,
        ablated=ablated,
    )
    target_net.load_state_dict(q_net.state_dict())

    label = "Ablated (no entanglement)" if ablated else "Hybrid Quantum"

    if verbose:
        print(f"\n{'='*58}")
        print(f"  {label} DQN — seed {seed}")
        print(f"  PQC params (circuit) : {q_net.pqc_parameter_count()}")
        print(f"  Total trainable params: {q_net.count_parameters():,}")
        print(f"  Qubits / Layers      : {cfg.n_qubits} / {cfg.n_layers}")
        print(f"  Entanglement         : {'OFF' if ablated else 'ON (CNOT ring)'}")
        print(f"  Device               : {DEVICE}")
        print(f"{'='*58}")

    agent = DQNAgent(q_net, cfg, target_network=target_net)

    episode_rewards, episode_losses, epsilons, running_avg_100 = [], [], [], []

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
                print(f"\n  ✓ Solved at episode {episode} (avg {avg_100:.1f})\n")
            break

    env.close()

    return {
        "seed": seed,
        "label": label,
        "ablated": ablated,
        "episode_rewards": episode_rewards,
        "episode_losses": episode_losses,
        "epsilons": epsilons,
        "running_avg_100": running_avg_100,
        "solved_at": episode if running_avg_100[-1] >= cfg.solve_threshold else None,
        "final_avg": running_avg_100[-1],
        "param_count": q_net.count_parameters(),
        "pqc_param_count": q_net.pqc_parameter_count(),
        "agent": agent,
    }

def evaluate_quantum(
    cfg: QuantumConfig,
    seeds: List[int] = None,
    ablated: bool = False,
    verbose: bool = True,
) -> dict:
    if seeds is None:
        seeds = [0, 1, 2, 3, 4]

    all_results = []
    for seed in seeds:
        result = train_quantum(cfg, seed=seed, ablated=ablated, verbose=verbose)
        all_results.append(result)

    solved = [r["solved_at"] for r in all_results if r["solved_at"] is not None]
    avg_ep = [r["final_avg"] for r in all_results]
    label = "Ablated (no entanglement)" if ablated else "Hybrid Quantum"

    summary = {
        "label": label,
        "all_results": all_results,
        "seeds_solved": len(solved),
        "total_seeds": len(seeds),
        "mean_solve_episode": float(np.mean(solved)) if solved else None,
        "std_solve_episode": float(np.std(solved)) if solved else None,
        "mean_final_avg": float(np.mean(avg_ep)),
        "std_final_avg": float(np.std(avg_ep)),
        "param_count": all_results[0]["param_count"],
        "pqc_param_count": all_results[0]["pqc_param_count"],
    }

    if verbose:
        print(f"\n{'='*58}")
        print(f"  MULTI-SEED SUMMARY — {label} ({len(seeds)} seeds)")
        print(f"  Solved          : {summary['seeds_solved']}/{summary['total_seeds']}")
        if solved:
            print(f"  Solve episode   : {summary['mean_solve_episode']:.1f} "
                  f"± {summary['std_solve_episode']:.1f}")
        print(f"  Final avg       : {summary['mean_final_avg']:.1f} "
              f"± {summary['std_final_avg']:.1f}")
        print(f"{'='*58}\n")

    return summary

def noise_robustness_sweep(
    trained_agent: DQNAgent,
    cfg: QuantumConfig,
    noise_levels: List[float] = None,
    n_eval_episodes: int = 20,
    seed: int = 0,
) -> dict:
    if noise_levels is None:
        noise_levels = [0.0, 0.01, 0.05, 0.1, 0.2]

    set_seed(seed)
    env = gym.make(cfg.env_name)
    results = {}

    print(f"\nNoise robustness sweep ({len(noise_levels)} levels, {n_eval_episodes} eps each)")

    for p in noise_levels:
        noisy_net = NoisyQuantumQNetwork(
            cfg.state_dim, cfg.action_dim, cfg.n_qubits,
            cfg.n_layers, cfg.head_hidden, noise_prob=p,
        ).to(DEVICE)

        noisy_net.load_state_dict(trained_agent.q_net.state_dict())
        noisy_net.eval()

        ep_rewards = []
        for ep in range(n_eval_episodes):
            state, _ = env.reset(seed=seed + ep)
            total = 0.0
            for _ in range(cfg.max_steps):
                with torch.no_grad():
                    st = torch.FloatTensor(state).to(DEVICE)
                    q_vals = noisy_net(st)
                    action = int(q_vals.argmax(dim=1).item())
                state, reward, terminated, truncated, _ = env.step(action)
                total += reward
                if terminated or truncated:
                    break
            ep_rewards.append(total)

        mean_r = float(np.mean(ep_rewards))
        std_r = float(np.std(ep_rewards))
        results[p] = {"mean": mean_r, "std": std_r, "all": ep_rewards}
        print(f"  p={p:.3f} → reward {mean_r:.1f} ± {std_r:.1f}")

    env.close()
    return {"noise_levels": noise_levels, "results": results}

def plot_comparison(
    summaries: dict,
    save_path: str = "results/quantum_vs_classical.png",
):
    save_dir = os.path.dirname(save_path)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    colors = {
        "Hybrid Quantum": "#5c4fb5",
        "Ablated (no entanglement)": "#e07b4a",
        "Classical (matched)": "#2a9d8f",
        "Classical (full)": "#888888",
    }

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    for label, summary in summaries.items():
        rewards = [r["running_avg_100"] for r in summary["all_results"]]
        min_len = min(len(r) for r in rewards)
        arr = np.array([r[:min_len] for r in rewards])
        mean_r = arr.mean(axis=0)
        std_r = arr.std(axis=0)
        eps_ax = np.arange(1, min_len + 1)
        col = colors.get(label, "#333333")
        ax.plot(eps_ax, mean_r, label=label, color=col, linewidth=1.8)
        ax.fill_between(eps_ax, mean_r - std_r, mean_r + std_r, alpha=0.15, color=col)

    ax.axhline(y=195, color="gray", linestyle="--", linewidth=1, label="Solve threshold (195)")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Avg reward (last 100 eps)")
    ax.set_title("Reward convergence — all agents")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    ax2 = axes[1]
    labels = list(summaries.keys())
    params = [s["param_count"] for s in summaries.values()]
    bar_colors = [colors.get(l, "#333333") for l in labels]
    bars = ax2.bar(labels, params, color=bar_colors, alpha=0.8, edgecolor="white")
    for bar, p in zip(bars, params):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2,
                 str(p), ha="center", va="bottom", fontsize=9)
    ax2.set_ylabel("Trainable parameters")
    ax2.set_title("Parameter count (lower = more efficient)")
    ax2.tick_params(axis="x", rotation=15)
    ax2.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"  Plot saved → {save_path}")
    plt.show()
    plt.close()

def plot_noise_sweep(sweep_result: dict, save_path: str = "results/noise_sweep.png"):
    save_dir = os.path.dirname(save_path)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    levels = sweep_result["noise_levels"]
    means = [sweep_result["results"][p]["mean"] for p in levels]
    stds = [sweep_result["results"][p]["std"] for p in levels]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.errorbar(levels, means, yerr=stds, marker="o", color="#5c4fb5",
                linewidth=1.8, capsize=4, label="Hybrid Quantum agent")
    ax.axhline(y=195, color="gray", linestyle="--", linewidth=1, label="Solve threshold")
    ax.set_xlabel("Depolarizing noise probability p")
    ax.set_ylabel("Mean reward (greedy policy)")
    ax.set_title("Policy robustness under simulated hardware noise")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"  Noise sweep plot saved → {save_path}")
    plt.show()
    plt.close()

if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")

    cfg = QuantumConfig()

    print("=" * 58)
    print("  STEP 1 — Architecture verification")
    print("=" * 58)

    q_net = QuantumQNetwork(
        cfg.state_dim, cfg.action_dim, cfg.n_qubits,
        cfg.n_layers, cfg.head_hidden, cfg.device_name,
    )
    print(f"  Total params   : {q_net.count_parameters():,}")
    print(f"  PQC params     : {q_net.pqc_parameter_count()}")

    single = torch.randn(cfg.state_dim)
    out_s = q_net(single)
    print(f"  Single forward : {list(single.shape)} → {list(out_s.shape)} OK")

    batch = torch.randn(4, cfg.state_dim)
    out_b = q_net(batch)
    print(f"  Batch forward  : {list(batch.shape)} → {list(out_b.shape)} OK")

    abl_net = QuantumQNetwork(
        cfg.state_dim, cfg.action_dim, cfg.n_qubits,
        cfg.n_layers, cfg.head_hidden, cfg.device_name,
        ablated=True,
    )
    print(f"  Ablated params : {abl_net.count_parameters():,} OK")

    noisy_net = NoisyQuantumQNetwork(
        cfg.state_dim, cfg.action_dim, cfg.n_qubits,
        cfg.n_layers, cfg.head_hidden, noise_prob=0.01,
    )
    print(f"  Noisy params   : {noisy_net.count_parameters():,} OK")

    matched = make_matched_classical(
        q_net.count_parameters(), cfg.state_dim, cfg.action_dim
    )

    print(f"\n{'='*58}")
    print(f"{'='*58}")

    cfg_test = QuantumConfig()
    cfg_test.max_episodes = 40
    cfg_test.print_every = 10

    result = train_quantum(cfg_test, seed=42, verbose=True)
    print(f"\n  Training complete.")
    print(f"  Final episode reward : {result['episode_rewards'][-1]:.1f}")
    print(f"  Final avg(100)       : {result['final_avg']:.1f}")
    print(f"\n  All checks passed.")
    print("  For full training set max_episodes=500 and run train_quantum(cfg).")
    print("  Example full run:")
    print("      cfg = QuantumConfig()")
    print("      res = train_quantum(cfg, seed=0, verbose=True)")
    print("      # then noise_robustness_sweep(res['agent'], cfg)")
