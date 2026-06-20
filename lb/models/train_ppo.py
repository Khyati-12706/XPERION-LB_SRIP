import os
import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.callbacks import BaseCallback
from models.cloud_env import CloudEnv

# ── Callback to track rewards during training ──────────────────
class RewardCallback(BaseCallback):
    def __init__(self):
        super().__init__()
        self.rewards      = []
        self.episode_reward = 0

    def _on_step(self):
        self.episode_reward += self.locals["rewards"][0]
        if self.locals["dones"][0]:
            self.rewards.append(self.episode_reward)
            self.episode_reward = 0
        return True


# ── Setup ──────────────────────────────────────────────────────
print("Setting up Cloud Environment...")
env = CloudEnv()

print("Checking environment compatibility...")
check_env(env)
print("Environment check passed ✅")

# ── Train PPO ──────────────────────────────────────────────────
print("\nTraining PPO agent...")
print("This will take 2-3 minutes...\n")

callback = RewardCallback()

model = PPO(
    "MlpPolicy",
    env,
    verbose=1,
    learning_rate=3e-4,
    n_steps=512,
    batch_size=64,
    n_epochs=10,
    gamma=0.99,
    ent_coef=0.01,        # encourages exploration
    tensorboard_log="results/tensorboard/"
)

model.learn(
    total_timesteps=50000,
    callback=callback
)

# ── Save Model ─────────────────────────────────────────────────
os.makedirs("models", exist_ok=True)
model.save("models/ppo_cloud_agent")
print("\nPPO model saved to models/ppo_cloud_agent.zip ✅")

# ── Plot Training Rewards ──────────────────────────────────────
if callback.rewards:
    plt.figure(figsize=(10, 4))
    plt.plot(callback.rewards, color="blue", alpha=0.6)

    # Smooth line
    if len(callback.rewards) > 10:
        smoothed = np.convolve(
            callback.rewards,
            np.ones(10)/10,
            mode="valid"
        )
        plt.plot(smoothed, color="red",
                 linewidth=2, label="Smoothed")

    plt.title("PPO Training Rewards over Episodes")
    plt.xlabel("Episode")
    plt.ylabel("Total Reward")
    plt.legend()
    plt.tight_layout()
    plt.savefig("results/ppo_training_rewards.png", dpi=150)
    plt.show()
    print("Training plot saved to results/ppo_training_rewards.png")

# ── Quick Evaluation ───────────────────────────────────────────
print("\nEvaluating trained agent...")
obs, _ = env.reset()
total_reward = 0
actions_taken = []

for _ in range(200):
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, done, _, info = env.step(int(action))
    total_reward += reward
    actions_taken.append(int(action))
    if done:
        break

stats = env.get_episode_stats()
print(f"\nEvaluation Results (200 steps):")
print(f"  Total Reward:       {total_reward:.4f}")
print(f"  Mean Latency:       {stats['mean_latency']:.2f} ms")
print(f"  Mean Energy:        {stats['mean_energy']:.2f} W")
print(f"  SLA Violation Rate: {stats['sla_violation_rate']*100:.1f}%")
print(f"  Server choices:     {set(actions_taken)}")