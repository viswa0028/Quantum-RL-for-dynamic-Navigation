# verify your environment first — run this before writing 
# a single line of DQN code

import gymnasium as gym
import numpy as np

env = gym.make("CartPole-v1")
obs, info = env.reset()
print("State shape:", obs.shape)     # should be (4,) — 4 state vars = 4 qubits later
print("Action space:", env.action_space)  # should be Discrete(2)

for _ in range(5):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    print(f"obs={obs}, reward={reward}, done={terminated}")
    if terminated:
        obs, info = env.reset()

env.close()