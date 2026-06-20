"""
Learning-Based Adaptive Load Balancing for Web-Network Systems
Complete Pipeline — runs all phases in sequence
Author: Khyati
"""

import os
import sys
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import warnings
warnings.filterwarnings("ignore")

# ── PDF save helper ────────────────────────────────────────────
def save_pdf(fig, filename, title):
    """Saves figure as PDF with consistent size and clear title."""
    fig.suptitle(title, fontsize=16, fontweight="bold", y=0.98)
    fig.savefig(
        f"results/{filename}.pdf",
        format="pdf",
        dpi=200,
        bbox_inches="tight"
    )
    print(f"  Saved → results/{filename}.pdf")

def section(title):
    print("\n" + "=" * 65)
    print(f"  {title}")
    print("=" * 65)

# ══════════════════════════════════════════════════════════════
# PHASE 1 — GENERATE DATASET
# ══════════════════════════════════════════════════════════════
def phase1_generate_data():
    section("PHASE 1 — Generating Cloud Workload Dataset")

    from sklearn.preprocessing import MinMaxScaler

    NUM_SERVERS = 5
    TIME_STEPS  = 5000
    np.random.seed(42)

    records = []
    for t in range(TIME_STEPS):
        daily_cycle = 0.3 * np.sin(2 * np.pi * t / 500)
        spike = np.random.choice([0, 0.4], p=[0.95, 0.05])

        for s in range(NUM_SERVERS):
            cpu     = np.clip(0.5 + daily_cycle + spike + np.random.normal(0, 0.1), 0.1, 0.95)
            ram     = np.clip(cpu * 0.8 + np.random.normal(0, 0.05), 0.1, 0.95)
            requests= np.clip(100 + 60*daily_cycle + spike*200 + np.random.normal(0,10), 10, 300)
            latency = np.clip(20 + 40*cpu + np.random.normal(0, 5), 5, 200)
            queue   = int(np.clip(requests*cpu*0.1 + np.random.normal(0,2), 0, 50))
            energy  = np.clip(100 + 150*cpu + np.random.normal(0, 5), 80, 260)
            sla_viol= 1 if latency > 100 else 0

            records.append({
                "timestep": t, "server_id": s,
                "cpu": round(cpu,4), "ram": round(ram,4),
                "requests": round(requests,2), "latency": round(latency,2),
                "queue_length": queue, "energy": round(energy,2),
                "sla_violation": sla_viol
            })

    df = pd.DataFrame(records)
    os.makedirs("data", exist_ok=True)
    df.to_csv("data/cluster_data.csv", index=False)

    print(f"  Dataset generated: {len(df)} rows x {len(df.columns)} columns")
    print(f"  Servers: {NUM_SERVERS} | Timesteps: {TIME_STEPS}")
    print(f"  Features: {list(df.columns)}")
    print(f"  CPU range:     {df.cpu.min():.2f} – {df.cpu.max():.2f}")
    print(f"  Latency range: {df.latency.min():.1f} – {df.latency.max():.1f} ms")
    print(f"  Energy range:  {df.energy.min():.1f} – {df.energy.max():.1f} W")
    print(f"  SLA violations: {df.sla_violation.sum()} / {len(df)} ({df.sla_violation.mean()*100:.1f}%)")

    # ── PDF 1: Dataset Visualization ──────────────────────────
    server0 = df[df["server_id"] == 0].reset_index(drop=True)
    fig, axes = plt.subplots(3, 2, figsize=(14, 12))

    axes[0,0].plot(server0["cpu"][:300],      color="#2980b9", linewidth=1.2)
    axes[0,0].set_title("CPU Utilization",    fontsize=12, fontweight="bold")
    axes[0,0].set_ylabel("Utilization (0–1)"); axes[0,0].set_xlabel("Timestep")
    axes[0,0].set_ylim(0, 1); axes[0,0].grid(alpha=0.3)

    axes[0,1].plot(server0["ram"][:300],      color="#27ae60", linewidth=1.2)
    axes[0,1].set_title("RAM Usage",          fontsize=12, fontweight="bold")
    axes[0,1].set_ylabel("Utilization (0–1)"); axes[0,1].set_xlabel("Timestep")
    axes[0,1].set_ylim(0, 1); axes[0,1].grid(alpha=0.3)

    axes[1,0].plot(server0["requests"][:300], color="#e67e22", linewidth=1.2)
    axes[1,0].set_title("Requests per Second",fontsize=12, fontweight="bold")
    axes[1,0].set_ylabel("Requests/sec");      axes[1,0].set_xlabel("Timestep")
    axes[1,0].grid(alpha=0.3)

    axes[1,1].plot(server0["latency"][:300],  color="#e74c3c", linewidth=1.2)
    axes[1,1].axhline(100, color="black", linestyle="--", alpha=0.5, label="SLA = 100ms")
    axes[1,1].set_title("Network Latency",    fontsize=12, fontweight="bold")
    axes[1,1].set_ylabel("Latency (ms)");      axes[1,1].set_xlabel("Timestep")
    axes[1,1].legend(); axes[1,1].grid(alpha=0.3)

    axes[2,0].plot(server0["energy"][:300],   color="#8e44ad", linewidth=1.2)
    axes[2,0].set_title("Energy Consumption", fontsize=12, fontweight="bold")
    axes[2,0].set_ylabel("Watts");             axes[2,0].set_xlabel("Timestep")
    axes[2,0].grid(alpha=0.3)

    axes[2,1].plot(server0["queue_length"][:300], color="#795548", linewidth=1.2)
    axes[2,1].set_title("Queue Length",       fontsize=12, fontweight="bold")
    axes[2,1].set_ylabel("Tasks in Queue");    axes[2,1].set_xlabel("Timestep")
    axes[2,1].grid(alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    save_pdf(fig, "phase1_dataset", "Phase 1 — Cloud Workload Dataset (Server 0, First 300 Timesteps)")
    plt.close()

    print("  Phase 1 complete ✅")
    return df


# ══════════════════════════════════════════════════════════════
# PHASE 2 — LSTM WORKLOAD PREDICTOR
# ══════════════════════════════════════════════════════════════
def phase2_lstm(df):
    section("PHASE 2 — LSTM Workload Predictor")

    import torch
    import torch.nn as nn
    from sklearn.preprocessing import MinMaxScaler
    from torch.utils.data import DataLoader, TensorDataset

    FEATURES        = ["cpu","ram","requests","latency","queue_length"]
    SEQUENCE_LENGTH = 10
    EPOCHS          = 20
    BATCH_SIZE      = 64

    data   = df[FEATURES].values
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(data)

    # Build sequences
    X_list, y_list = [], []
    for i in range(SEQUENCE_LENGTH, len(scaled)):
        X_list.append(scaled[i-SEQUENCE_LENGTH:i])
        y_list.append(scaled[i, 0])   # predict CPU

    X = torch.tensor(np.array(X_list), dtype=torch.float32)
    y = torch.tensor(np.array(y_list), dtype=torch.float32).unsqueeze(1)

    split   = int(0.8 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    loader = DataLoader(TensorDataset(X_train, y_train),
                        batch_size=BATCH_SIZE, shuffle=True)

    # Model
    class LSTMModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(input_size=5, hidden_size=64,
                                num_layers=2, batch_first=True,
                                dropout=0.2)
            self.fc1  = nn.Linear(64, 32)
            self.fc2  = nn.Linear(32, 1)

        def forward(self, x):
            out, (h, _) = self.lstm(x)
            out = torch.relu(self.fc1(h[-1]))
            return self.fc2(out)

    model     = LSTMModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.MSELoss()

    train_losses = []
    print(f"  Training LSTM for {EPOCHS} epochs...")

    for epoch in range(EPOCHS):
        model.train()
        epoch_loss = 0
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        avg = epoch_loss / len(loader)
        train_losses.append(avg)
        if (epoch+1) % 5 == 0:
            print(f"  Epoch {epoch+1:02d}/{EPOCHS} — Loss: {avg:.6f}")

    # Test
    model.eval()
    with torch.no_grad():
        preds  = model(X_test).numpy().flatten()
        actual = y_test.numpy().flatten()

    mae  = np.mean(np.abs(preds - actual))
    rmse = np.sqrt(np.mean((preds - actual)**2))
    print(f"  Test MAE:  {mae:.6f}")
    print(f"  Test RMSE: {rmse:.6f}")

    os.makedirs("models", exist_ok=True)
    torch.save(model.state_dict(), "models/lstm_model.pth")
    print("  Model saved → models/lstm_model.pth")

    # ── PDF 2: LSTM Results ────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    axes[0].plot(train_losses, color="#2980b9", linewidth=2, marker="o", markersize=4)
    axes[0].set_title("LSTM Training Loss (MSE) over Epochs",
                       fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("MSE Loss")
    axes[0].grid(alpha=0.3)

    show = 200
    axes[1].plot(actual[:show], color="#2ecc71", linewidth=1.5, label="Actual CPU")
    axes[1].plot(preds[:show],  color="#e74c3c", linewidth=1.5,
                 linestyle="--", label="Predicted CPU")
    axes[1].set_title(f"LSTM Prediction vs Actual (first {show} test samples)",
                       fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Sample"); axes[1].set_ylabel("Normalized CPU Load")
    axes[1].legend(); axes[1].grid(alpha=0.3)

    # Annotate metrics
    axes[1].text(0.02, 0.97, f"MAE: {mae:.4f}\nRMSE: {rmse:.4f}",
                 transform=axes[1].transAxes, fontsize=10,
                 verticalalignment="top",
                 bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    save_pdf(fig, "phase2_lstm", "Phase 2 — LSTM Workload Predictor: Training Loss and Prediction Accuracy")
    plt.close()

    print("  Phase 2 complete ✅")
    return model, scaler


# ══════════════════════════════════════════════════════════════
# PHASE 3 — DRL ENVIRONMENT + PPO TRAINING
# ══════════════════════════════════════════════════════════════
def phase3_ppo():
    section("PHASE 3 — DRL Agent (PPO) Training")

    import gymnasium as gym
    from gymnasium import spaces
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback

    # ── Cloud Environment ──────────────────────────────────────
    class CloudEnv(gym.Env):
        def __init__(self):
            super().__init__()
            df = pd.read_csv("data/cluster_data.csv")
            self.data        = df.values
            self.num_servers = 5
            self.current_step= 0
            self.max_steps   = len(df) // 5 - 1
            self.action_space      = spaces.Discrete(5)
            self.observation_space = spaces.Box(
                low=0.0, high=1.0, shape=(30,), dtype=np.float32)
            self.rewards, self.latencies = [], []
            self.energies, self.slas     = [], []

        def _get_obs(self):
            obs  = []
            base = self.current_step * self.num_servers
            for s in range(self.num_servers):
                idx = base + s
                if idx < len(self.data):
                    r = self.data[idx]
                    obs.extend([r[2], r[3],
                                min(r[4]/300,1), min(r[5]/200,1),
                                min(r[6]/50,1),  min(r[7]/260,1)])
                else:
                    obs.extend([0.0]*6)
            return np.array(obs, dtype=np.float32)

        def step(self, action):
            base = self.current_step * self.num_servers
            idx  = base + int(action)
            if idx < len(self.data):
                r = self.data[idx]
                cpu, latency = r[2], r[5]
                energy, sla  = r[7], r[8]
                requests     = r[4]
                reward = (0.30 * min(requests/300,1)
                        - 0.30 * min(latency/200,1)
                        - 0.20 * min(energy/260,1)
                        + 0.20 * (1-sla)
                        - 0.10 * (1 if cpu>0.85 else 0))
                info = {"latency":latency,"energy":energy,
                        "sla_violation":sla,"cpu":cpu}
            else:
                reward, info = 0.0, {"latency":0,"energy":0,
                                     "sla_violation":0,"cpu":0}
            self.rewards.append(reward)
            self.latencies.append(info["latency"])
            self.energies.append(info["energy"])
            self.slas.append(info["sla_violation"])
            self.current_step += 1
            done = self.current_step >= self.max_steps
            return self._get_obs(), reward, done, False, info

        def reset(self, seed=None, options=None):
            super().reset(seed=seed)
            self.current_step = 0
            self.rewards=[];self.latencies=[]
            self.energies=[];self.slas=[]
            return self._get_obs(), {}

    # ── Reward Callback ────────────────────────────────────────
    class RewardCB(BaseCallback):
        def __init__(self):
            super().__init__()
            self.ep_rewards = []
            self.ep_r = 0

        def _on_step(self):
            self.ep_r += self.locals["rewards"][0]
            if self.locals["dones"][0]:
                self.ep_rewards.append(self.ep_r)
                self.ep_r = 0
            return True

    print("  Training PPO agent (50,000 timesteps)...")
    print("  Reward = 0.30×Throughput - 0.30×Latency - 0.20×Energy + 0.20×SLA")

    env = CloudEnv()
    cb  = RewardCB()

    model = PPO("MlpPolicy", env, verbose=0,
                learning_rate=3e-4, n_steps=512,
                batch_size=64, n_epochs=10,
                gamma=0.99, ent_coef=0.01)
    model.learn(total_timesteps=50000, callback=cb)
    model.save("models/ppo_cloud_agent")
    print("  Model saved → models/ppo_cloud_agent.zip")

    # ── PDF 3: Training Rewards ────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    rw = cb.ep_rewards
    axes[0].plot(rw, color="#95a5a6", alpha=0.5, linewidth=0.8, label="Episode reward")
    if len(rw) > 10:
        smooth = np.convolve(rw, np.ones(10)/10, mode="valid")
        axes[0].plot(smooth, color="#2980b9", linewidth=2, label="Smoothed (10-ep avg)")
    axes[0].set_title("PPO Training — Episode Rewards", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Episode"); axes[0].set_ylabel("Total Reward")
    axes[0].legend(); axes[0].grid(alpha=0.3)

    # Reward distribution
    axes[1].hist(rw, bins=30, color="#2980b9", alpha=0.7, edgecolor="black")
    axes[1].axvline(np.mean(rw), color="red", linewidth=2,
                    linestyle="--", label=f"Mean: {np.mean(rw):.3f}")
    axes[1].set_title("Reward Distribution across Episodes",
                       fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Episode Reward"); axes[1].set_ylabel("Frequency")
    axes[1].legend(); axes[1].grid(alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    save_pdf(fig, "phase3_ppo_training",
             "Phase 3 — PPO Agent Training: Episode Rewards and Distribution")
    plt.close()

    print("  Phase 3 complete ✅")
    return CloudEnv, model


# ══════════════════════════════════════════════════════════════
# PHASE 4 — BASELINE COMPARISON
# ══════════════════════════════════════════════════════════════
def phase4_comparison(CloudEnv, model):
    section("PHASE 4 — Baseline Comparison")

    STEPS = 500
    print(f"  Evaluating all 3 methods over {STEPS} steps each...")

    def run_method(name, action_fn):
        env = CloudEnv()
        obs, _ = env.reset()
        rewards, lats, engs, slas = [], [], [], []
        for _ in range(STEPS):
            action = action_fn(obs, env)
            obs, r, done, _, info = env.step(action)
            rewards.append(r)
            lats.append(info["latency"])
            engs.append(info["energy"])
            slas.append(info["sla_violation"])
            if done:
                obs, _ = env.reset()
        print(f"  {name:20s} — Reward: {np.mean(rewards):.4f} | "
              f"Latency: {np.mean(lats):.1f}ms | "
              f"Energy: {np.mean(engs):.1f}W | "
              f"SLA violations: {np.mean(slas)*100:.1f}%")
        return rewards, lats, engs, slas

    rr_counter = [0]
    def round_robin(obs, env):
        a = rr_counter[0] % env.num_servers
        rr_counter[0] += 1
        return a

    def least_connection(obs, env):
        cpus = [obs[s*6] for s in range(env.num_servers)]
        return int(np.argmin(cpus))

    def ppo_agent(obs, env):
        action, _ = model.predict(obs, deterministic=True)
        return int(action)

    rr  = run_method("Round Robin",      round_robin)
    lc  = run_method("Least Connection", least_connection)
    ppo = run_method("PPO Agent (Ours)", ppo_agent)

    # ── PDF 4: Comparison ──────────────────────────────────────
    methods = ["Round Robin", "Least Connection", "PPO (Ours)"]
    colors  = ["#e74c3c",    "#f39c12",          "#2ecc71"]

    avg_r   = [np.mean(rr[0]),  np.mean(lc[0]),  np.mean(ppo[0])]
    avg_lat = [np.mean(rr[1]),  np.mean(lc[1]),  np.mean(ppo[1])]
    avg_eng = [np.mean(rr[2]),  np.mean(lc[2]),  np.mean(ppo[2])]
    avg_sla = [np.mean(rr[3])*100, np.mean(lc[3])*100, np.mean(ppo[3])*100]

    fig, axes = plt.subplots(2, 2, figsize=(14, 11))

    def bar_chart(ax, values, title, ylabel, suffix, add_threshold=None):
        bars = ax.bar(methods, values, color=colors,
                      edgecolor="black", linewidth=0.8, width=0.5)
        ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_ylim(0, max(values) * 1.3)
        ax.grid(axis="y", alpha=0.3)
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + max(values)*0.02,
                    f"{val:.2f}{suffix}",
                    ha="center", fontsize=11, fontweight="bold")
        if add_threshold:
            ax.axhline(add_threshold[0], color="red",
                       linestyle="--", alpha=0.7,
                       label=add_threshold[1])
            ax.legend(fontsize=9)

    bar_chart(axes[0,0], avg_lat, "Average Latency — Lower is Better",
              "Latency (ms)", "ms",
              add_threshold=(100, "SLA threshold = 100ms"))

    bar_chart(axes[0,1], avg_eng, "Average Energy Consumption — Lower is Better",
              "Energy (Watts)", "W")

    bar_chart(axes[1,0], avg_sla, "SLA Violation Rate (%) — Lower is Better",
              "Violation Rate (%)", "%")

    bar_chart(axes[1,1], avg_r,   "Average Reward — Higher is Better",
              "Reward", "")

    # Improvement annotations
    lat_imp = (avg_lat[0]-avg_lat[2])/avg_lat[0]*100
    eng_imp = (avg_eng[0]-avg_eng[2])/avg_eng[0]*100
    sla_imp = avg_sla[0]-avg_sla[2]
    rwd_imp = (avg_r[2]-avg_r[0])/abs(avg_r[0])*100 if avg_r[0]!=0 else 0

    summary = (f"PPO vs Round Robin improvements:\n"
               f"Latency ↓{lat_imp:.1f}%  |  "
               f"Energy ↓{eng_imp:.1f}%  |  "
               f"SLA violations ↓{sla_imp:.1f}pp  |  "
               f"Reward ↑{rwd_imp:.1f}%")
    fig.text(0.5, 0.01, summary, ha="center", fontsize=11,
             style="italic",
             bbox=dict(boxstyle="round", facecolor="#dfe6e9", alpha=0.8))

    plt.tight_layout(rect=[0, 0.05, 1, 0.93])
    save_pdf(fig, "phase4_comparison",
             "Phase 4 — Baseline Comparison: PPO vs Round Robin vs Least Connection")
    plt.close()

    print("  Phase 4 complete ✅")
    return avg_lat, avg_eng, avg_sla, avg_r


# ══════════════════════════════════════════════════════════════
# PHASE 5 — SHAP EXPLAINABILITY
# ══════════════════════════════════════════════════════════════
def phase5_shap(CloudEnv, model):
    section("PHASE 5 — SHAP Explainability")

    import shap

    env = CloudEnv()
    obs, _ = env.reset()

    # Collect samples
    samples = []
    for _ in range(100):
        action, _ = model.predict(obs, deterministic=True)
        samples.append(obs.copy())
        obs, _, done, _, _ = env.step(int(action))
        if done:
            obs, _ = env.reset()

    X          = np.array(samples)
    background = X[:20]

    def predict_fn(x):
        return np.array([int(model.predict(s, deterministic=True)[0]) for s in x])

    print("  Computing SHAP values (this takes ~1 minute)...")
    explainer   = shap.KernelExplainer(predict_fn, background)
    shap_values = explainer.shap_values(X[:30], nsamples=50)

    # Feature names — 5 servers x 6 metrics
    feature_names = []
    metrics = ["CPU","RAM","Requests","Latency","Queue","Energy"]
    for s in range(5):
        for m in metrics:
            feature_names.append(f"S{s}_{m}")

    # Mean absolute SHAP per feature
    if isinstance(shap_values, list):
        sv = np.abs(np.array(shap_values)).mean(axis=0)
    else:
        sv = np.abs(shap_values)

    mean_shap = sv.mean(axis=0)

    # Top 10 features
    top_idx  = np.argsort(mean_shap)[-10:][::-1]
    top_vals = mean_shap[top_idx]
    top_names= [feature_names[i] for i in top_idx]

    print(f"  Top 5 most influential features:")
    for i in range(5):
        print(f"    {top_names[i]:15s}  SHAP = {top_vals[i]:.4f}")

    # ── PDF 5: SHAP ────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))

    # Bar chart — top 10 features
    bar_colors = ["#2980b9" if "CPU" in n else
                  "#e74c3c" if "Latency" in n else
                  "#8e44ad" if "Energy" in n else
                  "#27ae60" for n in top_names]
    axes[0].barh(top_names[::-1], top_vals[::-1],
                 color=bar_colors[::-1], edgecolor="black", linewidth=0.6)
    axes[0].set_title("Top 10 Features by SHAP Importance",
                       fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Mean |SHAP Value|", fontsize=11)
    axes[0].grid(axis="x", alpha=0.3)
    for i, (val, name) in enumerate(zip(top_vals[::-1], top_names[::-1])):
        axes[0].text(val + 0.0005, i, f"{val:.4f}",
                     va="center", fontsize=9)

    # SHAP values for one sample decision
    sample_shap = sv[0] if len(sv.shape) > 1 else sv
    top10_shap  = sample_shap[top_idx]
    bar_c2 = ["#2ecc71" if v >= 0 else "#e74c3c" for v in top10_shap]
    axes[1].barh(top_names[::-1], top10_shap[::-1],
                 color=bar_c2[::-1], edgecolor="black", linewidth=0.6)
    axes[1].axvline(0, color="black", linewidth=1)
    axes[1].set_title("SHAP Values for One Scheduling Decision\n"
                       "(Green = pushes toward action, Red = against)",
                       fontsize=12, fontweight="bold")
    axes[1].set_xlabel("SHAP Value", fontsize=11)
    axes[1].grid(axis="x", alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    save_pdf(fig, "phase5_shap",
             "Phase 5 — SHAP Explainability: Feature Importance for PPO Scheduling Decisions")
    plt.close()

    print("  Phase 5 complete ✅")


# ══════════════════════════════════════════════════════════════
# PHASE 6 — KUBERNETES CONTROLLER RESULTS
# ══════════════════════════════════════════════════════════════
def phase6_kubernetes(CloudEnv, model):
    section("PHASE 6 — Kubernetes Controller Results")

    from kubernetes import client, config as k8s_config

    try:
        k8s_config.load_kube_config()
        apps_v1 = client.AppsV1Api()

        env = CloudEnv()
        obs, _ = env.reset()

        steps_data = []
        print("  Running PPO controller on live Kubernetes cluster...")
        print(f"  {'Step':>4} {'Action':>6} {'Replicas':>8} "
              f"{'Reward':>8} {'Latency':>10} {'Energy':>10} {'SLA':>6}")
        print("  " + "-"*60)

        current_replicas = 3

        for step in range(20):
            action, _ = model.predict(obs, deterministic=True)
            action     = int(action)

            # Scale decision
            if action <= 1 and current_replicas > 1:
                new_rep = max(1, current_replicas - 1)
            elif action >= 4 and current_replicas < 5:
                new_rep = min(5, current_replicas + 1)
            else:
                new_rep = current_replicas

            # Apply to Kubernetes
            apps_v1.patch_namespaced_deployment_scale(
                name="lb-app", namespace="default",
                body={"spec": {"replicas": new_rep}}
            )

            obs, reward, done, _, info = env.step(action)
            sla_str = "OK" if info["sla_violation"]==0 else "VIOLATED"

            print(f"  {step+1:>4} {action:>6} {current_replicas}→{new_rep:>5} "
                  f"{reward:>8.4f} {info['latency']:>8.1f}ms "
                  f"{info['energy']:>8.1f}W {sla_str:>8}")

            steps_data.append({
                "step": step+1, "action": action,
                "replicas": new_rep, "reward": reward,
                "latency": info["latency"],
                "energy": info["energy"],
                "sla": info["sla_violation"]
            })

            current_replicas = new_rep
            time.sleep(1)
            if done:
                obs, _ = env.reset()

        # ── PDF 6: Kubernetes Results ──────────────────────────
        sdf = pd.DataFrame(steps_data)

        fig, axes = plt.subplots(2, 2, figsize=(14, 11))

        axes[0,0].plot(sdf["step"], sdf["replicas"],
                       color="#2980b9", linewidth=2,
                       marker="o", markersize=6)
        axes[0,0].set_title("Kubernetes Pod Scaling by PPO Agent",
                              fontsize=12, fontweight="bold")
        axes[0,0].set_xlabel("Controller Step")
        axes[0,0].set_ylabel("Number of Replicas")
        axes[0,0].set_ylim(0, 6); axes[0,0].grid(alpha=0.3)

        axes[0,1].plot(sdf["step"], sdf["reward"],
                       color="#27ae60", linewidth=2,
                       marker="s", markersize=5)
        axes[0,1].axhline(sdf["reward"].mean(), color="red",
                           linestyle="--",
                           label=f"Mean={sdf['reward'].mean():.4f}")
        axes[0,1].set_title("PPO Agent Reward per Step",
                              fontsize=12, fontweight="bold")
        axes[0,1].set_xlabel("Controller Step")
        axes[0,1].set_ylabel("Reward")
        axes[0,1].legend(); axes[0,1].grid(alpha=0.3)

        axes[1,0].plot(sdf["step"], sdf["latency"],
                       color="#e74c3c", linewidth=2,
                       marker="^", markersize=5)
        axes[1,0].axhline(100, color="black", linestyle="--",
                           alpha=0.5, label="SLA = 100ms")
        axes[1,0].set_title("Latency per Step (SLA Threshold = 100ms)",
                              fontsize=12, fontweight="bold")
        axes[1,0].set_xlabel("Controller Step")
        axes[1,0].set_ylabel("Latency (ms)")
        axes[1,0].legend(); axes[1,0].grid(alpha=0.3)

        axes[1,1].plot(sdf["step"], sdf["energy"],
                       color="#8e44ad", linewidth=2,
                       marker="D", markersize=5)
        axes[1,1].axhline(sdf["energy"].mean(), color="red",
                           linestyle="--",
                           label=f"Mean={sdf['energy'].mean():.1f}W")
        axes[1,1].set_title("Energy Consumption per Step",
                              fontsize=12, fontweight="bold")
        axes[1,1].set_xlabel("Controller Step")
        axes[1,1].set_ylabel("Energy (Watts)")
        axes[1,1].legend(); axes[1,1].grid(alpha=0.3)

        plt.tight_layout(rect=[0, 0, 1, 0.93])
        save_pdf(fig, "phase6_kubernetes",
                 "Phase 6 — Kubernetes Deployment: PPO Live Controller Results")
        plt.close()

        print(f"\n  Summary:")
        print(f"  SLA violations:  {sdf['sla'].sum()} / {len(sdf)} steps")
        print(f"  Mean latency:    {sdf['latency'].mean():.1f} ms")
        print(f"  Mean energy:     {sdf['energy'].mean():.1f} W")
        print(f"  Mean reward:     {sdf['reward'].mean():.4f}")
        print("  Phase 6 complete ✅")

    except Exception as e:
        print(f"  Kubernetes not available: {e}")
        print("  Skipping Phase 6 — start Minikube and run again")


# ══════════════════════════════════════════════════════════════
# MAIN — Run all phases
# ══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    os.makedirs("models",  exist_ok=True)
    os.makedirs("data",    exist_ok=True)

    start = time.time()

    print("\n" + "█"*65)
    print("  LEARNING-BASED ADAPTIVE LOAD BALANCING")
    print("  FOR WEB-NETWORK SYSTEMS")
    print("  Complete Pipeline — All Phases")
    print("█"*65)

    df               = phase1_generate_data()
    lstm, scaler     = phase2_lstm(df)
    CloudEnv, model  = phase3_ppo()
    phase4_comparison(CloudEnv, model)
    phase5_shap(CloudEnv, model)
    phase6_kubernetes(CloudEnv, model)

    total = time.time() - start
    print("\n" + "█"*65)
    print(f"  ALL PHASES COMPLETE in {total/60:.1f} minutes")
    print("  PDFs saved in results/ folder:")
    for f in sorted(os.listdir("results")):
        if f.endswith(".pdf"):
            print(f"    → {f}")
    print("█"*65 + "\n")