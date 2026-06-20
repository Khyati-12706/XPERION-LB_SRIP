import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from models.cloud_env import CloudEnv

# ── Load environment and model ─────────────────────────────────
env   = CloudEnv()
model = PPO.load("models/ppo_cloud_agent")
STEPS = 500

# ══════════════════════════════════════════════════════════════
# BASELINE 1 — Round Robin
# Assigns tasks to servers in circular order 0,1,2,3,4,0,1...
# ══════════════════════════════════════════════════════════════
print("Running Round Robin...")
obs, _ = env.reset()
rr_rewards, rr_latencies, rr_energies, rr_sla = [], [], [], []
rr_counter = 0

for _ in range(STEPS):
    action = rr_counter % env.num_servers   # circular
    rr_counter += 1
    obs, reward, done, _, info = env.step(action)
    rr_rewards.append(reward)
    rr_latencies.append(info["latency"])
    rr_energies.append(info["energy"])
    rr_sla.append(info["sla_violation"])
    if done:
        obs, _ = env.reset()

# ══════════════════════════════════════════════════════════════
# BASELINE 2 — Least Connection
# Always picks server with lowest current CPU load
# ══════════════════════════════════════════════════════════════
print("Running Least Connection...")
obs, _ = env.reset()
lc_rewards, lc_latencies, lc_energies, lc_sla = [], [], [], []

for _ in range(STEPS):
    # Read CPU of all 5 servers from observation
    # obs shape = 30 (5 servers x 6 metrics)
    # cpu is index 0 of each server block
    cpu_values = [obs[s * 6] for s in range(env.num_servers)]
    action = int(np.argmin(cpu_values))   # pick least loaded
    obs, reward, done, _, info = env.step(action)
    lc_rewards.append(reward)
    lc_latencies.append(info["latency"])
    lc_energies.append(info["energy"])
    lc_sla.append(info["sla_violation"])
    if done:
        obs, _ = env.reset()

# ══════════════════════════════════════════════════════════════
# YOUR METHOD — PPO Agent
# ══════════════════════════════════════════════════════════════
print("Running PPO Agent...")
obs, _ = env.reset()
ppo_rewards, ppo_latencies, ppo_energies, ppo_sla = [], [], [], []

for _ in range(STEPS):
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, done, _, info = env.step(int(action))
    ppo_rewards.append(reward)
    ppo_latencies.append(info["latency"])
    ppo_energies.append(info["energy"])
    ppo_sla.append(info["sla_violation"])
    if done:
        obs, _ = env.reset()

# ══════════════════════════════════════════════════════════════
# RESULTS TABLE
# ══════════════════════════════════════════════════════════════
results = pd.DataFrame({
    "Method": [
        "Round Robin",
        "Least Connection",
        "PPO Agent (Ours)"
    ],
    "Avg Reward": [
        round(np.mean(rr_rewards),  4),
        round(np.mean(lc_rewards),  4),
        round(np.mean(ppo_rewards), 4)
    ],
    "Avg Latency (ms)": [
        round(np.mean(rr_latencies),  2),
        round(np.mean(lc_latencies),  2),
        round(np.mean(ppo_latencies), 2)
    ],
    "Avg Energy (W)": [
        round(np.mean(rr_energies),  2),
        round(np.mean(lc_energies),  2),
        round(np.mean(ppo_energies), 2)
    ],
    "SLA Violation Rate": [
        f"{np.mean(rr_sla)*100:.1f}%",
        f"{np.mean(lc_sla)*100:.1f}%",
        f"{np.mean(ppo_sla)*100:.1f}%"
    ]
})

print("\n" + "="*60)
print("COMPARISON RESULTS")
print("="*60)
print(results.to_string(index=False))
print("="*60)

results.to_csv("results/comparison_results.csv", index=False)
print("\nSaved to results/comparison_results.csv")

# ══════════════════════════════════════════════════════════════
# PLOTS
# ══════════════════════════════════════════════════════════════

fig, axes = plt.subplots(2, 2, figsize=(20, 14))
plt.rcParams.update({'font.size': 13})
fig.suptitle(
    "PPO vs Round Robin vs Least Connection",
    fontsize=14, fontweight="bold"
)

methods = ["Round Robin", "Least Connection", "PPO (Ours)"]
colors  = ["#e74c3c", "#f39c12", "#27ae60"]

# Plot 1 — Reward over time
axes[0,0].plot(rr_rewards,  color=colors[0],
               alpha=0.6, label="Round Robin")
axes[0,0].plot(lc_rewards,  color=colors[1],
               alpha=0.6, label="Least Connection")
axes[0,0].plot(ppo_rewards, color=colors[2],
               alpha=0.8, label="PPO (Ours)", linewidth=1.5)
axes[0,0].set_title("Reward over Time")
axes[0,0].set_xlabel("Step")
axes[0,0].set_ylabel("Reward")
axes[0,0].legend()

# Plot 2 — Average Latency bar chart
avg_lat = [
    np.mean(rr_latencies),
    np.mean(lc_latencies),
    np.mean(ppo_latencies)
]
bars = axes[0,1].bar(methods, avg_lat, color=colors)
axes[0,1].set_title("Average Latency (ms) — Lower is Better")
axes[0,1].set_ylabel("Latency (ms)")
for bar, val in zip(bars, avg_lat):
    axes[0,1].text(
        bar.get_x() + bar.get_width()/2,
        bar.get_height() + 0.5,
        f"{val:.1f}", ha="center", fontsize=10
    )

# Plot 3 — Average Energy bar chart
avg_eng = [
    np.mean(rr_energies),
    np.mean(lc_energies),
    np.mean(ppo_energies)
]
bars2 = axes[1,0].bar(methods, avg_eng, color=colors)
axes[1,0].set_title("Average Energy (W) — Lower is Better")
axes[1,0].set_ylabel("Energy (Watts)")
for bar, val in zip(bars2, avg_eng):
    axes[1,0].text(
        bar.get_x() + bar.get_width()/2,
        bar.get_height() + 0.5,
        f"{val:.1f}", ha="center", fontsize=10
    )

# Plot 4 — SLA Violation Rate bar chart
avg_sla = [
    np.mean(rr_sla) * 100,
    np.mean(lc_sla) * 100,
    np.mean(ppo_sla) * 100
]
bars3 = axes[1,1].bar(methods, avg_sla, color=colors)
axes[1,1].set_title("SLA Violation Rate (%) — Lower is Better")
axes[1,1].set_ylabel("Violation Rate (%)")
for bar, val in zip(bars3, avg_sla):
    axes[1,1].text(
        bar.get_x() + bar.get_width()/2,
        bar.get_height() + 0.3,
        f"{val:.1f}%", ha="center", fontsize=10
    )

plt.tight_layout()
plt.savefig("results/baseline_comparison.png",
            dpi=150, bbox_inches="tight")
plt.show()
print("Plot saved to results/baseline_comparison.png ✅")