import torch
import gymnasium as gym
import numpy as np
from quantum_dqn_colab import QuantumQNetwork, QuantumConfig, DEVICE

cfg = QuantumConfig()

model = QuantumQNetwork(
    state_dim=cfg.state_dim,
    action_dim=cfg.action_dim,
    n_qubits=cfg.n_qubits,
    n_layers=cfg.n_layers,
    head_hidden=cfg.head_hidden,
    device_name=cfg.device_name,
    ablated=False,               
).to(DEVICE)

model_path = "trained_quantum_q_network.pth"
model.load_state_dict(torch.load(model_path, map_location=DEVICE))
model.eval()
print(f"Model loaded from {model_path}")
print(f"Parameters: {model.count_parameters()}")

def test_agent(model, n_episodes=10, render=False, seed=42):
    env = gym.make("CartPole-v1", render_mode="human" if render else None)
    rewards = []

    for ep in range(n_episodes):
        state, _ = env.reset(seed=seed + ep)
        total_reward = 0.0
        done = False

        while not done:
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state).to(DEVICE)
                q_values = model(state_tensor)
                action = int(q_values.argmax().item())

            state, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward
            done = terminated or truncated

        rewards.append(total_reward)
        print(f"Episode {ep+1:2d} | Reward: {total_reward:.0f}")

    env.close()
    mean_r = np.mean(rewards)
    std_r  = np.std(rewards)
    print(f"\nAverage reward over {n_episodes} episodes: {mean_r:.1f} ± {std_r:.1f}")
    return rewards

# print("=== Greedy Evaluation (no rendering) ===")
# test_agent(model, n_episodes=15, render=False)
print("\n=== Live Demo (watch the agent) ===")
test_agent(model, n_episodes=30, render=True)