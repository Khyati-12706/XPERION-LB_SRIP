import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

np.random.seed(42)

# ── Configuration ──────────────────────────────────────────────
NUM_SERVERS   = 5      # number of servers in our cluster
TIME_STEPS    = 5000   # total time steps to simulate
SAVE_PATH     = "data/cluster_data.csv"

# ── Simulate realistic cloud workload ─────────────────────────
def generate_cluster_data(num_servers, time_steps):
    records = []

    for t in range(time_steps):

        # Base load follows a daily cycle (sine wave)
        daily_cycle = 0.3 * np.sin(2 * np.pi * t / 500)

        # Random spikes to simulate burst traffic
        spike = np.random.choice([0, 0.4], p=[0.95, 0.05])

        for s in range(num_servers):

            # CPU usage per server (0 to 1)
            cpu = np.clip(
                0.5 + daily_cycle + spike +
                np.random.normal(0, 0.1), 0.1, 0.95
            )

            # RAM usage correlated with CPU
            ram = np.clip(
                cpu * 0.8 + np.random.normal(0, 0.05),
                0.1, 0.95
            )

            # Requests per second
            requests = np.clip(
                100 + 60 * daily_cycle + spike * 200 +
                np.random.normal(0, 10), 10, 300
            )

            # Network latency (ms) — higher when load is high
            latency = np.clip(
                20 + 40 * cpu + np.random.normal(0, 5),
                5, 200
            )

            # Queue length
            queue = np.clip(
                int(requests * cpu * 0.1 +
                    np.random.normal(0, 2)), 0, 50
            )

            # Energy consumption (watts)
            energy = np.clip(
                100 + 150 * cpu + np.random.normal(0, 5),
                80, 260
            )

            # SLA violation (1 if latency > 100ms)
            sla_violation = 1 if latency > 100 else 0

            records.append({
                "timestep":      t,
                "server_id":     s,
                "cpu":           round(cpu, 4),
                "ram":           round(ram, 4),
                "requests":      round(requests, 2),
                "latency":       round(latency, 2),
                "queue_length":  queue,
                "energy":        round(energy, 2),
                "sla_violation": sla_violation
            })

    return pd.DataFrame(records)


# ── Generate & Save ────────────────────────────────────────────
print("Generating cluster workload data...")
df = generate_cluster_data(NUM_SERVERS, TIME_STEPS)

os.makedirs("data", exist_ok=True)
df.to_csv(SAVE_PATH, index=False)
print(f"Saved {len(df)} rows to {SAVE_PATH}")
print(df.head(10))
print("\nStats:")
print(df.describe())


# ── Plot to verify it looks realistic ─────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
fig.suptitle("Cluster Workload Data — Server 0", fontsize=14)

server0 = df[df["server_id"] == 0].reset_index(drop=True)

axes[0,0].plot(server0["cpu"][:200], color="blue")
axes[0,0].set_title("CPU Usage")
axes[0,0].set_ylabel("Utilization (0-1)")

axes[0,1].plot(server0["ram"][:200], color="green")
axes[0,1].set_title("RAM Usage")

axes[0,2].plot(server0["requests"][:200], color="orange")
axes[0,2].set_title("Requests/sec")

axes[1,0].plot(server0["latency"][:200], color="red")
axes[1,0].set_title("Latency (ms)")

axes[1,1].plot(server0["energy"][:200], color="purple")
axes[1,1].set_title("Energy (Watts)")

axes[1,2].plot(server0["queue_length"][:200], color="brown")
axes[1,2].set_title("Queue Length")

plt.tight_layout()
plt.savefig("data/workload_visualization.png", dpi=150)
plt.show()
print("\nPlot saved to data/workload_visualization.png")