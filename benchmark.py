# In quantum_dqn.py or a new benchmark.py file
from dynamic_nav_env import DynamicNavEnv, train_on_env
from quantum_dqn import QuantumConfig, QuantumQNetwork
from classical_dqn import DQNAgent
import copy

# Update config for 6-qubit environment
cfg = QuantumConfig()
cfg.state_dim    = 6
cfg.action_dim   = 4
cfg.n_qubits     = 6
cfg.hidden_dim   = 32
cfg.max_episodes = 500
cfg.print_every  = 50

# Build quantum agent
def make_quantum_agent(config):
    q_net = QuantumQNetwork(
        config.state_dim, config.action_dim,
        config.n_qubits, config.n_layers,
        config.head_hidden, config.device_name,
    )
    target_net = QuantumQNetwork(
        config.state_dim, config.action_dim,
        config.n_qubits, config.n_layers,
        config.head_hidden, config.device_name,
    )
    target_net.load_state_dict(q_net.state_dict())
    return DQNAgent(q_net, config, target_network=target_net)

# Run on easy first — always start easy
env = DynamicNavEnv(difficulty="easy")
result = train_on_env(env, make_quantum_agent, cfg, seed=42, verbose=True)
env.close()
print(f"Success rate: {result['success_rate']:.1f}%")