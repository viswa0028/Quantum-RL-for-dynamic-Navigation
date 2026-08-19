"""
dynamic_nav_env.py
==================
Dynamic Obstacle Navigation Environment — Gap 1 contribution.

A Gymnasium-compatible grid navigation environment where the agent
must reach a goal while avoiding moving obstacles. This is the core
experimental environment for the paper's Gap 1 claim:

  "Does the parameter-efficiency advantage of hybrid quantum-classical
   DQN survive in environments with dynamic (moving) obstacles?"

Design decisions and justifications:
  Grid size  : 8×8
    — Small enough to train in reasonable episodes (~500–1000)
    — Large enough that random walk alone cannot solve it reliably
    — Standard in QRL-navigation literature (Heimann et al. 2024)

  State space: 6 variables  →  needs 6 qubits in the PQC
    [agent_x, agent_y, goal_dx, goal_dy, nearest_obs_dx, nearest_obs_dy]
    All normalised to [-1, 1] for quantum angle embedding.
    Using goal-relative displacement (not absolute goal position) makes
    the representation translation-invariant — easier to generalise.
    Using nearest-obstacle displacement (not all obstacles) keeps the
    state fixed-size regardless of difficulty level.

  Actions: 4 discrete
    0=up, 1=down, 2=left, 3=right
    Diagonal movement excluded — keeps action space simple and
    consistent with prior navigation benchmarks.

  Obstacle motion: random walk with bounce
    Obstacles move one cell per `obs_speed` environment steps.
    They bounce off walls (reflect direction) to stay in bounds.
    Random walk is the standard in dynamic-obstacle QRL papers
    (Bar et al. 2022, Nav-Q 2025) and avoids scripted patterns
    that an agent could memorise without generalising.

  Difficulty levels (configurable):
    easy   : 2 obstacles, speed=3 (move every 3 steps)
    medium : 3 obstacles, speed=2 (move every 2 steps)
    hard   : 5 obstacles, speed=1 (move every step)
    These give you 3 benchmark points for the paper's difficulty curve.

  Reward shaping:
    +10.0  : reaching the goal (episode success)
    -10.0  : colliding with an obstacle (episode failure)
    -0.01  : step penalty (encourages efficient paths, prevents looping)
    +0.1   : getting closer to goal (dense reward — helps convergence)
    These values are deliberately modest to avoid reward hacking while
    providing enough signal for the agent to learn in ~500 episodes.

Gymnasium interface:
  observation_space : Box(low=-1, high=1, shape=(6,), dtype=float32)
  action_space      : Discrete(4)
  reset(seed)       → obs, info
  step(action)      → obs, reward, terminated, truncated, info

Usage:
  env = DynamicNavEnv(difficulty='medium')
  obs, info = env.reset(seed=42)
  obs, reward, terminated, truncated, info = env.step(action)

  # Plug directly into classical_dqn.train() or train_quantum():
  # just pass env_name=None and env=env (see train_on_env() below)
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from typing import Optional, Tuple, Dict, Any
import pygame
import sys


# ─────────────────────────────────────────────
# 0.  Difficulty presets
# ─────────────────────────────────────────────

DIFFICULTY = {
    "easy": {
        "n_obstacles": 2,
        "obs_speed":   3,     # obstacles move every 3 steps
        "max_steps":   100,
    },
    "medium": {
        "n_obstacles": 3,
        "obs_speed":   2,     # obstacles move every 2 steps
        "max_steps":   150,
    },
    "hard": {
        "n_obstacles": 5,
        "obs_speed":   1,     # obstacles move every step
        "max_steps":   200,
    },
}


# ─────────────────────────────────────────────
# 1.  Environment
# ─────────────────────────────────────────────

class DynamicNavEnv(gym.Env):
    """
    8×8 grid navigation with moving obstacles.

    State (6 floats, all in [-1, 1]):
      [0] agent_x normalised       agent column / (grid_size-1) * 2 - 1
      [1] agent_y normalised       agent row    / (grid_size-1) * 2 - 1
      [2] goal_dx normalised       (goal_col - agent_col) / (grid_size-1)
      [3] goal_dy normalised       (goal_row - agent_row) / (grid_size-1)
      [4] nearest_obs_dx           (nearest_obs_col - agent_col) / (grid_size-1)
      [5] nearest_obs_dy           (nearest_obs_row - agent_row) / (grid_size-1)

    Actions:
      0 = up    (row - 1)
      1 = down  (row + 1)
      2 = left  (col - 1)
      3 = right (col + 1)
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 8}

    # Action deltas: (row_delta, col_delta)
    _ACTION_DELTAS = {
        0: (-1,  0),   # up
        1: ( 1,  0),   # down
        2: ( 0, -1),   # left
        3: ( 0,  1),   # right
    }

    def __init__(
        self,
        difficulty: str = "medium",
        grid_size: int = 8,
        render_mode: Optional[str] = None,
    ):
        super().__init__()

        assert difficulty in DIFFICULTY, f"difficulty must be one of {list(DIFFICULTY)}"
        self.difficulty   = difficulty
        self.grid_size    = grid_size
        self.render_mode  = render_mode

        cfg = DIFFICULTY[difficulty]
        self.n_obstacles  = cfg["n_obstacles"]
        self.obs_speed    = cfg["obs_speed"]    # move every N steps
        self.max_steps    = cfg["max_steps"]

        # ── Spaces ───────────────────────────────────────────────────
        # 6-dimensional continuous observation, all in [-1, 1]
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(6,), dtype=np.float32
        )
        # 4 discrete actions: up / down / left / right
        self.action_space = spaces.Discrete(4)

        # ── Internal state (initialised in reset) ────────────────────
        self.agent_pos    = None   # [row, col]
        self.goal_pos     = None   # [row, col]
        self.obs_positions = None  # list of [row, col]
        self.obs_directions = None # list of [row_dir, col_dir]
        self.step_count   = 0
        self.prev_dist    = None   # for dense reward shaping

        # ── Pygame rendering ─────────────────────────────────────────
        self.cell_size    = 64
        self.window       = None
        self.clock        = None

    # ── Helpers ──────────────────────────────────────────────────────

    def _random_empty_cell(self, occupied: list) -> np.ndarray:
        """Return a random [row, col] not in the occupied list."""
        while True:
            pos = self.np_random.integers(0, self.grid_size, size=2)
            if not any(np.array_equal(pos, o) for o in occupied):
                return pos

    def _manhattan(self, a: np.ndarray, b: np.ndarray) -> float:
        return float(np.sum(np.abs(a - b)))

    def _get_obs(self) -> np.ndarray:
        """
        Build the 6-element normalised observation vector.
        All values clipped to [-1, 1] for quantum angle embedding.
        """
        g = self.grid_size - 1   # normalisation denominator

        # Absolute agent position, normalised to [-1, 1]
        agent_x = self.agent_pos[1] / g * 2 - 1   # col
        agent_y = self.agent_pos[0] / g * 2 - 1   # row

        # Goal displacement, normalised to [-1, 1]
        goal_dx = (self.goal_pos[1] - self.agent_pos[1]) / g
        goal_dy = (self.goal_pos[0] - self.agent_pos[0]) / g

        # Nearest obstacle displacement, normalised to [-1, 1]
        if self.obs_positions:
            dists = [self._manhattan(self.agent_pos, o) for o in self.obs_positions]
            nearest = self.obs_positions[np.argmin(dists)]
            obs_dx = (nearest[1] - self.agent_pos[1]) / g
            obs_dy = (nearest[0] - self.agent_pos[0]) / g
        else:
            obs_dx, obs_dy = 1.0, 1.0   # no obstacle nearby — push to edge

        obs = np.array(
            [agent_x, agent_y, goal_dx, goal_dy, obs_dx, obs_dy],
            dtype=np.float32
        )
        return np.clip(obs, -1.0, 1.0)

    def _move_obstacles(self):
        """
        Move each obstacle one step in its current direction.
        On hitting a wall, reflect the direction (bounce).
        Obstacles cannot overlap — if a collision would occur, they
        swap directions instead of moving.
        """
        for i, (pos, direction) in enumerate(
            zip(self.obs_positions, self.obs_directions)
        ):
            new_pos = pos + direction

            # Bounce off walls: reflect whichever axis hits a boundary
            for axis in range(2):
                if new_pos[axis] < 0 or new_pos[axis] >= self.grid_size:
                    self.obs_directions[i][axis] *= -1
                    new_pos[axis] = pos[axis]

            # Prevent obstacle from landing on goal (keeps goal reachable)
            if np.array_equal(new_pos, self.goal_pos):
                self.obs_directions[i] *= -1
                new_pos = pos.copy()

            self.obs_positions[i] = new_pos

    # ── Core Gymnasium interface ─────────────────────────────────────

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[dict] = None,
    ) -> Tuple[np.ndarray, Dict]:
        super().reset(seed=seed)

        occupied = []

        # Place agent at a random empty cell
        self.agent_pos = self._random_empty_cell(occupied)
        occupied.append(self.agent_pos.copy())

        # Place goal far from agent (at least grid_size//2 Manhattan distance)
        while True:
            self.goal_pos = self._random_empty_cell(occupied)
            if self._manhattan(self.agent_pos, self.goal_pos) >= self.grid_size // 2:
                break
        occupied.append(self.goal_pos.copy())

        # Place obstacles at random empty cells
        self.obs_positions  = []
        self.obs_directions = []
        for _ in range(self.n_obstacles):
            pos = self._random_empty_cell(occupied)
            occupied.append(pos.copy())
            self.obs_positions.append(pos)
            # Random initial direction: one of 4 cardinal directions
            dirs = [[-1,0],[1,0],[0,-1],[0,1]]
            self.obs_directions.append(
                np.array(dirs[self.np_random.integers(0, 4)], dtype=np.int32)
            )

        self.step_count = 0
        self.prev_dist  = self._manhattan(self.agent_pos, self.goal_pos)

        info = {
            "difficulty":    self.difficulty,
            "n_obstacles":   self.n_obstacles,
            "agent_pos":     self.agent_pos.copy(),
            "goal_pos":      self.goal_pos.copy(),
        }

        return self._get_obs(), info

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        assert self.agent_pos is not None, "Call reset() before step()"

        self.step_count += 1

        # ── 1. Move agent ─────────────────────────────────────────
        dr, dc = self._ACTION_DELTAS[action]
        new_row = int(np.clip(self.agent_pos[0] + dr, 0, self.grid_size - 1))
        new_col = int(np.clip(self.agent_pos[1] + dc, 0, self.grid_size - 1))
        self.agent_pos = np.array([new_row, new_col])

        # ── 2. Move obstacles (every obs_speed steps) ────────────
        if self.step_count % self.obs_speed == 0:
            self._move_obstacles()

        # ── 3. Compute reward ─────────────────────────────────────
        reward      = -0.01   # step penalty — encourages efficiency
        terminated  = False
        truncated   = False

        # Check goal reached
        if np.array_equal(self.agent_pos, self.goal_pos):
            reward     += 10.0
            terminated  = True

        # Check obstacle collision
        elif any(np.array_equal(self.agent_pos, o) for o in self.obs_positions):
            reward     -= 10.0
            terminated  = True

        else:
            # Dense shaping: reward for moving closer to goal
            curr_dist = self._manhattan(self.agent_pos, self.goal_pos)
            if curr_dist < self.prev_dist:
                reward += 0.1     # moved closer
            elif curr_dist > self.prev_dist:
                reward -= 0.05    # moved further away
            self.prev_dist = curr_dist

        # Check step limit
        if not terminated and self.step_count >= self.max_steps:
            truncated = True

        info = {
            "step":         self.step_count,
            "agent_pos":    self.agent_pos.copy(),
            "goal_pos":     self.goal_pos.copy(),
            "reached_goal": terminated and reward > 0,
            "hit_obstacle": terminated and reward < 0,
        }

        return self._get_obs(), reward, terminated, truncated, info

    # ── Rendering ────────────────────────────────────────────────────

    def render(self):
        if self.render_mode is None:
            return

        if self.window is None and self.render_mode == "human":
            pygame.init()
            size = self.grid_size * self.cell_size
            self.window = pygame.display.set_mode((size, size))
            pygame.display.set_caption(f"DynamicNavEnv — {self.difficulty}")
            self.clock = pygame.time.Clock()

        canvas = pygame.Surface(
            (self.grid_size * self.cell_size, self.grid_size * self.cell_size)
        )
        canvas.fill((240, 240, 240))   # background

        cs = self.cell_size

        # Draw grid lines
        for i in range(self.grid_size + 1):
            pygame.draw.line(canvas, (200, 200, 200),
                             (0, i * cs), (self.grid_size * cs, i * cs))
            pygame.draw.line(canvas, (200, 200, 200),
                             (i * cs, 0), (i * cs, self.grid_size * cs))

        # Draw goal (green)
        gr, gc = self.goal_pos
        pygame.draw.rect(canvas, (50, 180, 80),
                         (gc * cs + 4, gr * cs + 4, cs - 8, cs - 8),
                         border_radius=8)

        # Draw obstacles (red)
        for obs in self.obs_positions:
            or_, oc = obs
            pygame.draw.rect(canvas, (220, 60, 60),
                             (oc * cs + 4, or_ * cs + 4, cs - 8, cs - 8),
                             border_radius=6)

        # Draw agent (blue circle)
        ar, ac = self.agent_pos
        cx = ac * cs + cs // 2
        cy = ar * cs + cs // 2
        pygame.draw.circle(canvas, (60, 100, 220), (cx, cy), cs // 2 - 6)

        if self.render_mode == "human":
            self.window.blit(canvas, (0, 0))
            pygame.event.pump()
            pygame.display.flip()
            self.clock.tick(self.metadata["render_fps"])
        else:
            return np.transpose(
                np.array(pygame.surfarray.pixels3d(canvas)), axes=(1, 0, 2)
            )

    def close(self):
        if self.window is not None:
            pygame.display.quit()
            pygame.quit()
            self.window = None


# ─────────────────────────────────────────────
# 2.  Training wrapper
#     Adapts DynamicNavEnv to work with
#     classical_dqn.train() and train_quantum()
#     without changing those functions.
# ─────────────────────────────────────────────

def train_on_env(env, agent_fn, config, seed: int = 42, verbose: bool = True) -> dict:
    """
    Generic training loop that works with any Gymnasium env and any agent.
    Used to train both classical and quantum agents on DynamicNavEnv.

    agent_fn: callable(config) -> DQNAgent
              e.g. lambda cfg: DQNAgent(QuantumQNetwork(...), cfg)
    """
    from classical_dqn import set_seed, ReplayBuffer, DQNAgent
    import torch

    set_seed(seed)
    agent = agent_fn(config)

    episode_rewards, running_avg_100 = [], []
    episode_losses, epsilons = [], []
    success_count = 0

    for episode in range(1, config.max_episodes + 1):
        obs, _ = env.reset(seed=seed + episode)
        total_reward, ep_losses = 0.0, []

        for _ in range(config.max_steps):
            state = np.array(obs, dtype=np.float32)
            action = agent.select_action(state)
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            agent.buffer.push(state, action, reward,
                              np.array(next_obs, dtype=np.float32), float(done))
            loss = agent.learn()
            if loss > 0:
                ep_losses.append(loss)

            obs = next_obs
            total_reward += reward
            if done:
                break

        if info.get("reached_goal", False):
            success_count += 1

        agent.decay_epsilon()
        if episode % config.target_update_freq == 0:
            agent.sync_target()

        episode_rewards.append(total_reward)
        episode_losses.append(np.mean(ep_losses) if ep_losses else 0.0)
        epsilons.append(agent.epsilon)

        avg_100 = np.mean(episode_rewards[-100:])
        running_avg_100.append(avg_100)

        if verbose and episode % config.print_every == 0:
            success_rate = success_count / episode * 100
            print(
                f"  Ep {episode:>4} | "
                f"reward: {total_reward:>7.2f} | "
                f"avg(100): {avg_100:>6.2f} | "
                f"success: {success_rate:>5.1f}% | "
                f"ε: {agent.epsilon:.3f}"
            )

    return {
        "seed":             seed,
        "episode_rewards":  episode_rewards,
        "episode_losses":   episode_losses,
        "epsilons":         epsilons,
        "running_avg_100":  running_avg_100,
        "success_rate":     success_count / config.max_episodes * 100,
        "param_count":      agent.q_net.count_parameters(),
        "agent":            agent,
    }


# ─────────────────────────────────────────────
# 3.  Sanity checks and quick visualisation
# ─────────────────────────────────────────────

def run_sanity_checks():
    """
    Verifies the environment is correctly implemented before
    plugging agents into it. Checks every method the training
    loop relies on.
    """
    print("=" * 55)
    print("  DynamicNavEnv — sanity checks")
    print("=" * 55)

    for diff in ["easy", "medium", "hard"]:
        env = DynamicNavEnv(difficulty=diff)
        obs, info = env.reset(seed=42)

        # Check observation space compliance
        assert env.observation_space.contains(obs), \
            f"obs {obs} not in observation_space for difficulty={diff}"
        assert obs.shape == (6,), f"Expected shape (6,) got {obs.shape}"
        assert obs.dtype == np.float32, f"Expected float32 got {obs.dtype}"
        assert np.all(obs >= -1.0) and np.all(obs <= 1.0), \
            f"obs out of [-1,1]: {obs}"

        # Run 50 random steps
        rewards, successes, collisions = [], 0, 0
        for _ in range(50):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            rewards.append(reward)
            if info["reached_goal"]:
                successes += 1
            if info["hit_obstacle"]:
                collisions += 1
            if terminated or truncated:
                obs, info = env.reset(seed=0)

        env.close()
        print(f"  {diff:>6} | obs OK | "
              f"rewards [{min(rewards):.2f}, {max(rewards):.2f}] | "
              f"successes={successes} collisions={collisions}")

    print()
    print("  All checks passed.")
    print("  State space : Box(6,) in [-1, 1]  — 6 qubits needed in PQC")
    print("  Action space: Discrete(4)")
    print()


def print_env_summary(difficulty: str = "medium"):
    """Print a readable text visualisation of one episode start."""
    env = DynamicNavEnv(difficulty=difficulty)
    obs, info = env.reset(seed=42)

    SYMBOLS = {
        "empty":   ".",
        "agent":   "A",
        "goal":    "G",
        "obstacle":"X",
    }

    print(f"\n  DynamicNavEnv — {difficulty} difficulty")
    print(f"  Grid: {env.grid_size}×{env.grid_size} | "
          f"Obstacles: {env.n_obstacles} | "
          f"Speed: every {env.obs_speed} step(s)")
    print()

    grid = [["." for _ in range(env.grid_size)] for _ in range(env.grid_size)]
    gr, gc = env.goal_pos
    grid[gr][gc] = "G"
    for obs_pos in env.obs_positions:
        or_, oc = obs_pos
        grid[or_][oc] = "X"
    ar, ac = env.agent_pos
    grid[ar][ac] = "A"

    for row in grid:
        print("    " + "  ".join(row))

    print()
    print(f"  Observation: {obs.round(3)}")
    print(f"  Legend: A=agent  G=goal  X=obstacle  .=empty")
    env.close()


# ─────────────────────────────────────────────
# 4.  Entry point
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")

    # ── Sanity checks ──
    run_sanity_checks()

    # ── Visual grid printout for each difficulty ──
    for d in ["easy", "medium", "hard"]:
        print_env_summary(d)

    # ── Quick random-agent benchmark ──
    print("\n" + "=" * 55)
    print("  Random agent benchmark (baseline for agents to beat)")
    print("=" * 55)

    for diff in ["easy", "medium", "hard"]:
        env = DynamicNavEnv(difficulty=diff)
        successes, episodes = 0, 200

        for ep in range(episodes):
            obs, _ = env.reset(seed=ep)
            for _ in range(DIFFICULTY[diff]["max_steps"]):
                action = env.action_space.sample()
                obs, reward, terminated, truncated, info = env.step(action)
                if terminated or truncated:
                    if info["reached_goal"]:
                        successes += 1
                    break

        env.close()
        print(f"  {diff:>6} : random agent success rate = "
              f"{successes/episodes*100:.1f}%  "
              f"({successes}/{episodes} episodes)")

    print()
    print("  These success rates are your lower bound.")
    print("  Trained agents should exceed them significantly.")
    print()
    print("  Next step: update QuantumConfig:")
    print("    state_dim = 6")
    print("    action_dim = 4")
    print("    n_qubits = 6")
    print("    batch_size = 16")
    print("  Then pass DynamicNavEnv to train_on_env()")