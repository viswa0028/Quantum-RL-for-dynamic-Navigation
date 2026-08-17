import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import torch
from quantum_dqn_colab import QuantumConfig, train_quantum, evaluate_quantum, plot_comparison

def plot_quantum_dqn_results(summary: dict, save_path: str = "results/quantum_dqn.png"):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    all_rewards = [r["running_avg_100"] for r in summary["all_results"]]
    min_len = min(len(r) for r in all_rewards)
    all_rewards = np.array([r[:min_len] for r in all_rewards])

    mean_r = all_rewards.mean(axis=0)
    std_r  = all_rewards.std(axis=0)
    eps    = np.arange(1, min_len + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # Left: PQC Quantum DQN Reward Curve
    ax = axes[0]
    ax.plot(eps, mean_r, color="#5c4fb5", linewidth=2.0, label="PQC Quantum DQN (4 qubits, 5 layers)")
    ax.fill_between(eps, mean_r - std_r, mean_r + std_r, alpha=0.2, color="#5c4fb5")
    ax.axhline(y=195, color="gray", linestyle="--", linewidth=1.2, label="Solve Threshold (195)")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Avg Reward (last 100 eps)")
    ax.set_title("Quantum DQN (PQC) — CartPole-v1 Performance")
    ax.legend(fontsize=9, loc="upper left")
    ax.grid(True, alpha=0.3)

    # Right: Exploration Decay
    ax2 = axes[1]
    for r in summary["all_results"]:
        ax2.plot(r["epsilons"], alpha=0.5, linewidth=1.2, color="#e07b4a")
    ax2.set_xlabel("Episode")
    ax2.set_ylabel("Epsilon (ε)")
    ax2.set_title("Exploration Decay Curve")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"  PQC Quantum DQN plot saved -> {save_path}")
    plt.close()

if __name__ == "__main__":
    print("=== Training & Plotting PQC Quantum DQN ===")
    cfg = QuantumConfig()
    cfg.max_episodes = 250
    cfg.print_every = 25

    # Run multi-seed evaluation
    seeds = [0, 1, 2]
    summary = evaluate_quantum(cfg, seeds=seeds, verbose=True)

    # Generate PQC plot identical to classical_dqn.png
    plot_quantum_dqn_results(summary, save_path="results/quantum_dqn.png")

    # Save best performing agent weights
    best_res = max(summary["all_results"], key=lambda r: r["final_avg"])
    torch.save(best_res["agent"].q_net.state_dict(), "trained_quantum_q_network.pth")
    print(f"Saved best model checkpoint to trained_quantum_q_network.pth (Final avg: {best_res['final_avg']:.1f})")
