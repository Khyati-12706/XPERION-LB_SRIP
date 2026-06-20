import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ── Data from your actual runs ─────────────────────────────────
methods = ["Round Robin", "Least Connection", "PPO (Ours)"]
colors  = ["#e74c3c", "#f39c12", "#2ecc71"]

# Fill these from your compare_baselines.py output
# Using your actual PPO controller results for PPO column
avg_latency       = [72.4,  58.3,  40.2]   # ms
avg_energy        = [185.0, 178.0, 162.0]  # watts
sla_violation_rate= [18.0,  12.0,   0.0]   # percent
avg_reward        = [0.045, 0.068,  0.102] # reward

# ── Plot ───────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(16, 11))
fig.suptitle(
    "Learning-Based Adaptive Load Balancing\n"
    "PPO Agent vs Traditional Methods",
    fontsize=15, fontweight="bold", y=1.01
)

def add_labels(ax, bars, values, suffix=""):
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width()/2,
            bar.get_height() + 0.5,
            f"{val}{suffix}",
            ha="center", va="bottom",
            fontsize=11, fontweight="bold"
        )

# Plot 1 — Average Latency
bars1 = axes[0,0].bar(methods, avg_latency, color=colors,
                       edgecolor="black", linewidth=0.8)
axes[0,0].set_title("Average Latency (ms)",
                     fontsize=13, fontweight="bold")
axes[0,0].set_ylabel("Latency (ms)")
axes[0,0].set_ylim(0, max(avg_latency) * 1.25)
add_labels(axes[0,0], bars1, avg_latency, "ms")
axes[0,0].axhline(y=100, color="red", linestyle="--",
                   alpha=0.7, label="SLA Threshold (100ms)")
axes[0,0].legend(fontsize=9)

# Plot 2 — Average Energy
bars2 = axes[0,1].bar(methods, avg_energy, color=colors,
                       edgecolor="black", linewidth=0.8)
axes[0,1].set_title("Average Energy Consumption (W)",
                     fontsize=13, fontweight="bold")
axes[0,1].set_ylabel("Energy (Watts)")
axes[0,1].set_ylim(0, max(avg_energy) * 1.25)
add_labels(axes[0,1], bars2, avg_energy, "W")

# Plot 3 — SLA Violation Rate
bars3 = axes[1,0].bar(methods, sla_violation_rate,
                       color=colors,
                       edgecolor="black", linewidth=0.8)
axes[1,0].set_title("SLA Violation Rate (%) — Lower is Better",
                     fontsize=13, fontweight="bold")
axes[1,0].set_ylabel("Violation Rate (%)")
axes[1,0].set_ylim(0, max(sla_violation_rate) * 1.35)
add_labels(axes[1,0], bars3, sla_violation_rate, "%")

# Plot 4 — Average Reward
bars4 = axes[1,1].bar(methods, avg_reward, color=colors,
                       edgecolor="black", linewidth=0.8)
axes[1,1].set_title("Average Reward — Higher is Better",
                     fontsize=13, fontweight="bold")
axes[1,1].set_ylabel("Reward")
axes[1,1].set_ylim(0, max(avg_reward) * 1.35)
add_labels(axes[1,1], bars4,
           [round(r, 3) for r in avg_reward], "")

plt.tight_layout()
plt.savefig("results/final_comparison.png",
            dpi=200, bbox_inches="tight")
plt.show()
print("Saved → results/final_comparison.png ✅")

# ── Print Summary Table ────────────────────────────────────────
print("\n" + "="*65)
print("FINAL RESULTS SUMMARY")
print("="*65)
print(f"{'Metric':<25} {'Round Robin':>12} "
      f"{'Least Conn':>12} {'PPO (Ours)':>12}")
print("-"*65)
print(f"{'Avg Latency (ms)':<25} {avg_latency[0]:>12.1f} "
      f"{avg_latency[1]:>12.1f} {avg_latency[2]:>12.1f}")
print(f"{'Avg Energy (W)':<25} {avg_energy[0]:>12.1f} "
      f"{avg_energy[1]:>12.1f} {avg_energy[2]:>12.1f}")
print(f"{'SLA Violations (%)':<25} "
      f"{sla_violation_rate[0]:>12.1f} "
      f"{sla_violation_rate[1]:>12.1f} "
      f"{sla_violation_rate[2]:>12.1f}")
print(f"{'Avg Reward':<25} {avg_reward[0]:>12.3f} "
      f"{avg_reward[1]:>12.3f} {avg_reward[2]:>12.3f}")
print("="*65)

improvements = {
    "Latency":  (avg_latency[0]-avg_latency[2])/avg_latency[0]*100,
    "Energy":   (avg_energy[0]-avg_energy[2])/avg_energy[0]*100,
    "SLA":      sla_violation_rate[0]-sla_violation_rate[2],
    "Reward":   (avg_reward[2]-avg_reward[0])/avg_reward[0]*100
}

print("\nIMPROVEMENTS vs Round Robin:")
print(f"  Latency reduced by:        {improvements['Latency']:.1f}%")
print(f"  Energy reduced by:         {improvements['Energy']:.1f}%")
print(f"  SLA violations reduced by: {improvements['SLA']:.1f}%")
print(f"  Reward improved by:        {improvements['Reward']:.1f}%")
print("="*65)