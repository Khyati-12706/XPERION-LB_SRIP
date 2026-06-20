import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

class CloudEnv(gym.Env):
    """
    Custom Gymnasium environment simulating a 5-server cloud cluster.
    State:  [cpu, ram, requests, latency, queue_length, energy] for current server
    Action: which server (0-4) to assign the incoming task to
    Reward: throughput - latency_penalty - energy_penalty + sla_bonus
    """

    def __init__(self, data_path="data/cluster_data.csv"):
        super().__init__()

        # Load real workload data
        df = pd.read_csv(data_path)
        self.data = df.values  # all rows
        self.num_servers = 5
        self.current_step = 0
        self.max_steps = len(df) // self.num_servers - 1

        # Action space: choose which server (0 to 4)
        self.action_space = spaces.Discrete(self.num_servers)

        # Observation space: 6 metrics for each of 5 servers = 30 values
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(self.num_servers * 6,),
            dtype=np.float32
        )

        # Track metrics for results
        self.episode_rewards    = []
        self.episode_latencies  = []
        self.episode_energies   = []
        self.sla_violations     = []

    def _get_obs(self):
        """Get current state — 6 metrics x 5 servers = 30 values"""
        obs = []
        base = self.current_step * self.num_servers

        for s in range(self.num_servers):
            idx = base + s
            if idx < len(self.data):
                row = self.data[idx]
                # columns: timestep, server_id, cpu, ram,
                #          requests, latency, queue_length,
                #          energy, sla_violation
                cpu     = row[2]
                ram     = row[3]
                req     = min(row[4] / 300.0, 1.0)   # normalize
                lat     = min(row[5] / 200.0, 1.0)
                queue   = min(row[6] / 50.0,  1.0)
                energy  = min(row[7] / 260.0, 1.0)
                obs.extend([cpu, ram, req, lat, queue, energy])
            else:
                obs.extend([0.0] * 6)

        return np.array(obs, dtype=np.float32)

    def _calculate_reward(self, action):
        """
        Multi-objective reward:
        +throughput  (more requests handled = good)
        -latency     (high latency = bad)
        -energy      (high energy use = bad)
        +sla_bonus   (no violation = good)
        """
        base = self.current_step * self.num_servers
        idx  = base + action   # chosen server

        if idx >= len(self.data):
            return 0.0, {}

        row = self.data[idx]
        cpu           = row[2]
        latency       = row[5]
        energy        = row[7]
        sla_violation = row[8]
        requests      = row[4]

        # Normalize each component to 0-1
        throughput_score = min(requests / 300.0, 1.0)
        latency_penalty  = min(latency  / 200.0, 1.0)
        energy_penalty   = min(energy   / 260.0, 1.0)
        sla_bonus        = 1.0 if sla_violation == 0 else 0.0

        # Overload penalty — don't assign to heavily loaded server
        overload_penalty = 1.0 if cpu > 0.85 else 0.0

        # Final reward formula (matches your proposed methodology)
        reward = (
            0.30 * throughput_score
          - 0.30 * latency_penalty
          - 0.20 * energy_penalty
          + 0.20 * sla_bonus
          - 0.10 * overload_penalty
        )

        info = {
            "latency":       latency,
            "energy":        energy,
            "sla_violation": sla_violation,
            "cpu":           cpu,
            "chosen_server": action
        }

        return float(reward), info

    def step(self, action):
        reward, info = self._calculate_reward(action)

        # Track for logging
        self.episode_latencies.append(info.get("latency", 0))
        self.episode_energies.append(info.get("energy", 0))
        self.sla_violations.append(info.get("sla_violation", 0))
        self.episode_rewards.append(reward)

        self.current_step += 1
        done = self.current_step >= self.max_steps

        obs = self._get_obs()
        return obs, reward, done, False, info

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step    = 0
        self.episode_rewards   = []
        self.episode_latencies = []
        self.episode_energies  = []
        self.sla_violations    = []
        obs = self._get_obs()
        return obs, {}

    def get_episode_stats(self):
        return {
            "mean_reward":        np.mean(self.episode_rewards),
            "mean_latency":       np.mean(self.episode_latencies),
            "mean_energy":        np.mean(self.episode_energies),
            "sla_violation_rate": np.mean(self.sla_violations),
        }