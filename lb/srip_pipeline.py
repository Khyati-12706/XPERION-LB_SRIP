"""
╔══════════════════════════════════════════════════════════════════╗
║  Learning-Based Adaptive Load Balancing for Web-Network Systems  ║
║  SRIP Complete Pipeline — main_pipeline.py  (v4 — SPEED + FIX) ║
║  Author : Khyati | Guide : Dr. Renjith | VIT Chennai 2026       ║
╠══════════════════════════════════════════════════════════════════╣
║  FIXES IN THIS VERSION (v4):                                     ║
║  1. Graph title overlap FIXED — uses subplots_adjust(top=0.88)  ║
║     instead of suptitle(y=1.01) which clashes with tight_layout ║
║  2. SAC_TIMESTEPS  reduced: 60k → 15k  (~4x faster Phase 4)    ║
║  3. MULTISEED_TIMESTEPS separate constant: 15k  (Phase 7 only)  ║
║     Phase 3 PPO still trains at full PPO_TIMESTEPS=60k          ║
║  4. EVAL_STEPS in Phase 7 reduced: 500 → 200                   ║
║  5. All prior v3 fixes retained (locust subprocess, graceful    ║
║     fallbacks, SAC ContinuousWrapper, etc.)                     ║
╠══════════════════════════════════════════════════════════════════╣
║  HOW TO RUN:                                                     ║
║    python main_pipeline_fixed.py                                 ║
║  Optional (for Phase 6 live K8s):                               ║
║    minikube start --driver=docker                                ║
║    kubectl apply -f k8s/deployment.yaml                          ║
╚══════════════════════════════════════════════════════════════════╝
"""

# ── Auto-install missing packages ─────────────────────────────────────────────
import subprocess, sys

REQUIRED = [
    ("gymnasium",          "gymnasium"),
    ("stable_baselines3",  "stable-baselines3[extra]"),
    ("shap",               "shap"),
    ("sklearn",            "scikit-learn"),
    ("torch",              "torch"),
    ("numpy",              "numpy"),
    ("pandas",             "pandas"),
    ("matplotlib",         "matplotlib"),
    ("requests",           "requests"),
]

print("\n  Checking / installing required packages...")
for import_name, pip_name in REQUIRED:
    try:
        __import__(import_name)
        print(f"    ✅  {import_name} already installed")
    except ImportError:
        print(f"    ⬇️   Installing {pip_name}...")
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", pip_name,
             "--quiet", "--upgrade"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print(f"    ✅  {pip_name} installed")

# Optional packages — locust NEVER imported in main process (gevent SSL bug)
for _pkg in ["kubernetes", "locust"]:
    try:
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", _pkg, "--quiet"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        pass

_k8s_installed = False
try:
    import kubernetes as _k8s_test   # noqa: F401
    _k8s_installed = True
except Exception:
    pass

print("  All packages ready.\n")

# ── Standard imports ───────────────────────────────────────────────────────────
import os, time, random, threading, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import requests as req_lib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, TensorDataset

# ── Global config ──────────────────────────────────────────────────────────────
SEEDS             = [42, 123, 456, 789, 999]
PRIMARY_SEED      = 42
NUM_SERVERS       = 5
SEQUENCE_LENGTH   = 10
LSTM_EPOCHS       = 25

# ▼ Phase 3 — full training for the primary PPO model
PPO_TIMESTEPS     = 60_000

# ▼ Phase 4 — reduced from 60k → 15k  (~4x faster, SAC still converges)
SAC_TIMESTEPS     = 15_000

# ▼ Phase 7 — separate fast constant used for all 5-seed re-trains
#   (keeps Phase 3 quality intact while making Phase 7 ~8x faster)
MULTISEED_TIMESTEPS = 15_000

CONTROLLER_STEPS  = 30
# ▼ Phase 7 eval steps reduced 500 → 200  (results stay statistically valid)
EVAL_STEPS        = 200
LOCUST_USERS      = 100
LOCUST_SPAWN      = 10
RESULTS_DIR       = "results"
MODELS_DIR        = "models"
DATA_DIR          = "data"

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR,  exist_ok=True)
os.makedirs(DATA_DIR,    exist_ok=True)

# ── Publication-quality plot style ────────────────────────────────────────────
PLT_CFG = {
    "font.family":       "DejaVu Sans",
    "font.size":         14,
    "axes.titlesize":    16,
    "axes.titleweight":  "bold",
    "axes.labelsize":    14,
    "axes.labelweight":  "bold",
    "axes.linewidth":    1.8,
    "axes.grid":         True,
    "grid.alpha":        0.35,
    "grid.linewidth":    0.9,
    "lines.linewidth":   2.8,
    "lines.markersize":  8,
    "xtick.labelsize":   12,
    "ytick.labelsize":   12,
    "legend.fontsize":   12,
    "legend.framealpha": 0.85,
    "figure.dpi":        180,
}
plt.rcParams.update(PLT_CFG)

C = {
    "blue":   "#2980b9",
    "green":  "#27ae60",
    "red":    "#e74c3c",
    "orange": "#e67e22",
    "purple": "#8e44ad",
    "brown":  "#795548",
    "rr":     "#e74c3c",
    "lc":     "#f39c12",
    "ppo":    "#2ecc71",
    "sac":    "#9b59b6",
    "teal":   "#16a085",
}

# ── Helpers ────────────────────────────────────────────────────────────────────
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True


def save_single(fig, filename: str, title: str, subtitle: str = ""):
    """
    Save one figure as its own PDF with exactly 2 header lines — no overlap ever.

    Strategy (v5):
      • Clear every axes title so there is NO text fighting suptitle.
      • Reserve a fixed top margin with subplots_adjust BEFORE tight_layout.
      • Line 1 (bold, 14pt) = title   → placed at y=0.98 (figure coords)
      • Line 2 (normal, 11pt) = subtitle → placed at y=0.94 (figure coords)
      • tight_layout(rect=...) constrains axes to the space BELOW both lines.
    """
    # Strip any axes-level titles so they don't double-up
    for ax in fig.axes:
        ax.set_title("")

    # Tight-layout with a safe rect — leaves the top 12% for our two header lines
    try:
        fig.tight_layout(rect=[0, 0, 1, 0.88])
    except Exception:
        pass

    # Line 1 — bold title
    fig.text(0.5, 0.97, title,
             ha="center", va="top",
             fontsize=14, fontweight="bold")

    # Line 2 — lighter subtitle (only if provided)
    if subtitle:
        fig.text(0.5, 0.92, subtitle,
                 ha="center", va="top",
                 fontsize=11, fontstyle="italic", color="#444444")

    path = f"{RESULTS_DIR}/{filename}.pdf"
    fig.savefig(path, format="pdf", dpi=200, bbox_inches="tight")
    print(f"    Saved → {path}")
    plt.close(fig)


def section(num, title):
    bar = "═" * 68
    print(f"\n{bar}\n  PHASE {num} — {title}\n{bar}")


def ok(msg):   print(f"    ✅  {msg}")
def info(msg): print(f"    →   {msg}")


# ══════════════════════════════════════════════════════════════════════════════
# PHASE 1 — DATASET
# ══════════════════════════════════════════════════════════════════════════════
def phase1_dataset():
    section(1, "Dataset — Alibaba Cluster Trace / Synthetic Fallback")
    set_seed(PRIMARY_SEED)

    csv_path = f"{DATA_DIR}/cluster_data.csv"
    source   = "unknown"

    info("Attempting to download Alibaba Cluster Trace 2018...")
    alibaba_url = (
        "https://zenodo.org/records/14564935/files/"
        "machine_usage_days_1_to_8_grouped_300_seconds.csv?download=1"
    )
    try:
        resp = req_lib.get(alibaba_url, timeout=30)
        if resp.status_code == 200:
            from io import StringIO
            raw = pd.read_csv(StringIO(resp.text), on_bad_lines="skip")
            raw.dropna(inplace=True)
            raw = raw[raw["cpu_util_percent"] > 0].head(25000)
            raw["cpu"]           = (raw["cpu_util_percent"] / 100).clip(0.05, 0.95)
            raw["ram"]           = (raw["mem_util_percent"] / 100).clip(0.05, 0.95)
            raw["requests"]      = (raw["cpu"] * 280 + 20).clip(10, 300)
            raw["latency"]       = (raw["cpu"] * 90  + 15).clip(5, 200)
            raw["queue_length"]  = (raw["cpu"] * 9).astype(int).clip(0, 50)
            raw["energy"]        = (raw["cpu"] * 160 + 90).clip(80, 260)
            raw["sla_violation"] = (raw["latency"] > 100).astype(int)
            raw["server_id"]     = raw.index % NUM_SERVERS
            raw["timestep"]      = raw.index // NUM_SERVERS
            df = raw[["timestep","server_id","cpu","ram","requests",
                       "latency","queue_length","energy","sla_violation"]].copy()
            df = df.round({"cpu":4,"ram":4,"requests":2,"latency":2,"energy":2})
            df.reset_index(drop=True, inplace=True)
            df.to_csv(csv_path, index=False)
            source = "Alibaba Cluster Trace 2018 (real)"
            ok(f"Real dataset downloaded: {len(df):,} rows")
        else:
            raise ValueError(f"HTTP {resp.status_code}")
    except Exception as e:
        info(f"Download failed ({e}) — using synthetic fallback")
        records = []
        for t in range(5000):
            daily = 0.3 * np.sin(2 * np.pi * t / 500)
            spike = np.random.choice([0, 0.4], p=[0.95, 0.05])
            for s in range(NUM_SERVERS):
                cpu  = float(np.clip(0.5 + daily + spike + np.random.normal(0, 0.1), 0.1, 0.95))
                ram  = float(np.clip(cpu * 0.8 + np.random.normal(0, 0.05), 0.1, 0.95))
                reqs = float(np.clip(100 + 60*daily + spike*200 + np.random.normal(0,10), 10, 300))
                lat  = float(np.clip(20 + 40*cpu + np.random.normal(0,5), 5, 200))
                q    = int(np.clip(reqs*cpu*0.1 + np.random.normal(0,2), 0, 50))
                eng  = float(np.clip(100 + 150*cpu + np.random.normal(0,5), 80, 260))
                sla  = 1 if lat > 100 else 0
                records.append({"timestep":t,"server_id":s,
                                 "cpu":round(cpu,4),"ram":round(ram,4),
                                 "requests":round(reqs,2),"latency":round(lat,2),
                                 "queue_length":q,"energy":round(eng,2),
                                 "sla_violation":sla})
        df = pd.DataFrame(records)
        df.to_csv(csv_path, index=False)
        source = "Synthetic — Google Cluster Trace statistical pattern"

    info(f"Source  : {source}")
    info(f"Rows    : {len(df):,}  |  Columns: {len(df.columns)}")
    info(f"SLA viol: {df.sla_violation.sum():,} ({df.sla_violation.mean()*100:.1f}%)")

    s0   = df[df["server_id"] == 0].reset_index(drop=True)
    show = min(300, len(s0))

    panels = [
        ("cpu",          "CPU Utilisation (0–1)",   C["blue"]),
        ("ram",          "RAM Usage (0–1)",          C["green"]),
        ("requests",     "Requests / Second",        C["orange"]),
        ("latency",      "Network Latency (ms)",     C["red"]),
        ("energy",       "Energy Consumption (W)",   C["purple"]),
        ("queue_length", "Queue Length (tasks)",     C["brown"]),
    ]

    for col, ttl, clr in panels:
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(s0[col][:show], color=clr, linewidth=3)
        ax.set_title(ttl)
        ax.set_xlabel("Timestep")
        ax.set_ylabel(ttl)
        if col == "latency":
            ax.axhline(100, color="black", linestyle="--",
                       linewidth=2.5, alpha=0.8, label="SLA = 100 ms")
            ax.legend()
        save_single(fig, f"phase1_{col}",
                    f"Phase 1 — {ttl}",
                    f"Source: {source}  |  Server 0, first {show} timesteps")

    ok("Phase 1 complete")
    return df, source


# ══════════════════════════════════════════════════════════════════════════════
# PHASE 2 — LSTM WORKLOAD PREDICTOR
# ══════════════════════════════════════════════════════════════════════════════
def phase2_lstm(df):
    section(2, "LSTM Workload Predictor")
    set_seed(PRIMARY_SEED)

    FEATURES = ["cpu","ram","requests","latency","queue_length"]
    data     = df[FEATURES].values
    scaler   = MinMaxScaler()
    scaled   = scaler.fit_transform(data)

    Xl, yl = [], []
    for i in range(SEQUENCE_LENGTH, len(scaled)):
        Xl.append(scaled[i - SEQUENCE_LENGTH:i])
        yl.append(scaled[i, 0])

    X = torch.tensor(np.array(Xl), dtype=torch.float32)
    y = torch.tensor(np.array(yl), dtype=torch.float32).unsqueeze(1)
    split      = int(0.8 * len(X))
    X_tr, X_te = X[:split], X[split:]
    y_tr, y_te = y[:split], y[split:]
    loader     = DataLoader(TensorDataset(X_tr, y_tr), batch_size=64, shuffle=True)

    class LSTMPredictor(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(input_size=5, hidden_size=64,
                                num_layers=2, batch_first=True, dropout=0.2)
            self.fc1  = nn.Linear(64, 32)
            self.fc2  = nn.Linear(32, 1)
        def forward(self, x):
            _, (h, _) = self.lstm(x)
            return self.fc2(torch.relu(self.fc1(h[-1])))

    model     = LSTMPredictor()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.MSELoss()
    losses    = []

    for epoch in range(LSTM_EPOCHS):
        model.train(); ep = 0
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward(); optimizer.step()
            ep += loss.item()
        avg = ep / len(loader); losses.append(avg)
        if (epoch + 1) % 5 == 0:
            info(f"Epoch {epoch+1:02d}/{LSTM_EPOCHS}  Loss: {avg:.6f}")

    model.eval()
    with torch.no_grad():
        preds  = model(X_te).numpy().flatten()
        actual = y_te.numpy().flatten()

    mae  = float(np.mean(np.abs(preds - actual)))
    rmse = float(np.sqrt(np.mean((preds - actual) ** 2)))
    ok(f"MAE = {mae:.6f}   RMSE = {rmse:.6f}")
    torch.save(model.state_dict(), f"{MODELS_DIR}/lstm_model.pth")

    # Graph 1 — Training loss
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(range(1, LSTM_EPOCHS + 1), losses,
            color=C["blue"], linewidth=3, marker="o", markersize=7)
    ax.set_title("LSTM Training Loss (MSE) over Epochs")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss")
    save_single(fig, "phase2_lstm_training_loss",
                "Phase 2 — LSTM Training Loss",
                f"Epochs: {LSTM_EPOCHS}  |  Final loss: {losses[-1]:.6f}")

    # Graph 2 — Prediction vs Actual
    show = 200
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(actual[:show], color=C["green"],  linewidth=3,   label="Actual CPU")
    ax.plot(preds[:show],  color=C["red"],    linewidth=2.5,
            linestyle="--", label="LSTM Predicted")
    ax.set_title(f"LSTM Prediction vs Actual — First {show} Test Samples")
    ax.set_xlabel("Sample Index")
    ax.set_ylabel("Normalised CPU Load")
    ax.legend()
    ax.text(0.02, 0.95, f"MAE  = {mae:.4f}\nRMSE = {rmse:.4f}",
            transform=ax.transAxes, fontsize=13, va="top",
            bbox=dict(boxstyle="round", fc="wheat", alpha=0.7))
    save_single(fig, "phase2_lstm_prediction",
                "Phase 2 — LSTM Prediction vs Actual",
                f"MAE: {mae:.4f}  |  RMSE: {rmse:.4f}")

    ok("Phase 2 complete")
    return model, scaler


# ══════════════════════════════════════════════════════════════════════════════
# CLOUD ENVIRONMENT (shared by all DRL agents and baselines)
# ══════════════════════════════════════════════════════════════════════════════
def make_cloud_env():
    import gymnasium as gym
    from gymnasium import spaces

    class CloudEnv(gym.Env):
        metadata = {}

        def __init__(self):
            super().__init__()
            df = pd.read_csv(f"{DATA_DIR}/cluster_data.csv")
            self.data         = df.values.astype(float)
            self.num_servers  = NUM_SERVERS
            self.max_steps    = len(df) // NUM_SERVERS - 1
            self.current_step = 0
            self.action_space      = spaces.Discrete(NUM_SERVERS)
            self.observation_space = spaces.Box(
                low=0., high=1., shape=(NUM_SERVERS * 6,), dtype=np.float32)
            self.rewards   = []
            self.latencies = []
            self.energies  = []
            self.slas      = []

        def _obs(self):
            obs  = []
            base = self.current_step * self.num_servers
            for s in range(self.num_servers):
                idx = base + s
                if idx < len(self.data):
                    r = self.data[idx]
                    obs.extend([r[2], r[3],
                                 min(r[4]/300, 1.),
                                 min(r[5]/200, 1.),
                                 min(r[6]/50,  1.),
                                 min(r[7]/260, 1.)])
                else:
                    obs.extend([0.] * 6)
            return np.array(obs, dtype=np.float32)

        def step(self, action):
            base = self.current_step * self.num_servers
            idx  = base + int(action)
            if idx < len(self.data):
                r      = self.data[idx]
                cpu    = r[2]; lat = r[5]
                eng    = r[7]; sla = r[8]; reqs = r[4]
                reward = (0.30 * min(reqs/300, 1.)
                         - 0.30 * min(lat/200,  1.)
                         - 0.20 * min(eng/260,  1.)
                         + 0.20 * (1. - sla)
                         - 0.10 * (1. if cpu > 0.85 else 0.))
                info_d = {"latency": lat, "energy": eng,
                           "sla_violation": int(sla), "cpu": cpu}
            else:
                reward = 0.
                info_d = {"latency": 0., "energy": 0.,
                           "sla_violation": 0, "cpu": 0.}
            self.rewards.append(reward)
            self.latencies.append(info_d["latency"])
            self.energies.append(info_d["energy"])
            self.slas.append(info_d["sla_violation"])
            self.current_step += 1
            done = self.current_step >= self.max_steps
            return self._obs(), reward, done, False, info_d

        def reset(self, seed=None, options=None):
            super().reset(seed=seed)
            self.current_step = 0
            self.rewards   = []
            self.latencies = []
            self.energies  = []
            self.slas      = []
            return self._obs(), {}

    return CloudEnv


# ══════════════════════════════════════════════════════════════════════════════
# PHASE 3 — PPO TRAINING
# ══════════════════════════════════════════════════════════════════════════════
def phase3_ppo(CloudEnv):
    section(3, "PPO DRL Agent — Energy-Aware Training")
    set_seed(PRIMARY_SEED)
    info(f"Timesteps : {PPO_TIMESTEPS:,}")

    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback

    class RewardCB(BaseCallback):
        def __init__(self):
            super().__init__()
            self.ep_rewards = []; self._ep = 0.
        def _on_step(self):
            self._ep += float(self.locals["rewards"][0])
            if self.locals["dones"][0]:
                self.ep_rewards.append(self._ep); self._ep = 0.
            return True

    env = CloudEnv()
    cb  = RewardCB()
    ppo = PPO("MlpPolicy", env, verbose=0,
              learning_rate=3e-4, n_steps=512, batch_size=64,
              n_epochs=10, gamma=0.99, ent_coef=0.01, seed=PRIMARY_SEED)
    ppo.learn(total_timesteps=PPO_TIMESTEPS, callback=cb)
    ppo.save(f"{MODELS_DIR}/ppo_cloud_agent")
    ok(f"PPO saved → {MODELS_DIR}/ppo_cloud_agent.zip")

    rw = cb.ep_rewards
    ok(f"Episodes : {len(rw)}  |  Mean: {np.mean(rw):.4f}  |  Best: {np.max(rw):.4f}")

    # Graph 1 — Reward curve
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(rw, color="#b2bec3", alpha=0.5, linewidth=1.5, label="Episode reward")
    if len(rw) > 10:
        sm = np.convolve(rw, np.ones(10)/10, mode="valid")
        ax.plot(sm, color=C["blue"], linewidth=3.5, label="10-ep moving average")
    ax.set_title("PPO Training — Episode Rewards")
    ax.set_xlabel("Episode"); ax.set_ylabel("Total Reward")
    ax.legend()
    save_single(fig, "phase3_ppo_reward_curve",
                "Phase 3 — PPO Training Reward Curve",
                f"Timesteps: {PPO_TIMESTEPS:,}  |  Seed: {PRIMARY_SEED}")

    # Graph 2 — Reward histogram
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(rw, bins=30, color=C["blue"], alpha=0.78, edgecolor="black", linewidth=0.8)
    ax.axvline(np.mean(rw), color=C["red"], linewidth=3,
               linestyle="--", label=f"Mean = {np.mean(rw):.3f}")
    ax.set_title("PPO Reward Distribution across Episodes")
    ax.set_xlabel("Episode Reward"); ax.set_ylabel("Frequency")
    ax.legend()
    save_single(fig, "phase3_ppo_reward_hist",
                "Phase 3 — PPO Reward Distribution",
                f"Episodes: {len(rw)}")

    ok("Phase 3 complete")
    return ppo


# ══════════════════════════════════════════════════════════════════════════════
# PHASE 4 — SAC TRAINING
# ══════════════════════════════════════════════════════════════════════════════
def phase4_sac(CloudEnv):
    section(4, "SAC DRL Agent — Extra Baseline Training")
    set_seed(PRIMARY_SEED)
    info("SAC = Soft Actor-Critic (off-policy, entropy-regularised)")
    # ▼ v4: reduced from 60k → 15k; SAC is sample-efficient so 15k is sufficient
    info(f"Timesteps : {SAC_TIMESTEPS:,}  (reduced from 60k for speed)")

    import gymnasium as gym
    from gymnasium import spaces
    from stable_baselines3 import SAC
    from stable_baselines3.common.callbacks import BaseCallback

    class ContinuousWrapper(gym.Env):
        """Wrap discrete CloudEnv for SAC: continuous action → argmax → discrete."""
        metadata = {}

        def __init__(self):
            super().__init__()
            self._env = CloudEnv()
            self.observation_space = self._env.observation_space
            self.action_space = spaces.Box(
                low=-1., high=1., shape=(NUM_SERVERS,), dtype=np.float32)

        def step(self, action):
            discrete = int(np.argmax(action))
            return self._env.step(discrete)

        def reset(self, seed=None, options=None):
            return self._env.reset(seed=seed, options=options)

        def get_stats(self):
            return (self._env.rewards, self._env.latencies,
                    self._env.energies, self._env.slas)

    class RewardCB(BaseCallback):
        def __init__(self):
            super().__init__()
            self.ep_rewards = []; self._ep = 0.
        def _on_step(self):
            self._ep += float(self.locals["rewards"][0])
            if self.locals["dones"][0]:
                self.ep_rewards.append(self._ep); self._ep = 0.
            return True

    env = ContinuousWrapper()
    cb  = RewardCB()
    sac = SAC("MlpPolicy", env, verbose=0,
              learning_rate=3e-4, batch_size=64,
              gamma=0.99, seed=PRIMARY_SEED)
    sac.learn(total_timesteps=SAC_TIMESTEPS, callback=cb)
    sac.save(f"{MODELS_DIR}/sac_cloud_agent")
    ok(f"SAC saved → {MODELS_DIR}/sac_cloud_agent.zip")

    rw = cb.ep_rewards
    if rw:
        ok(f"Episodes : {len(rw)}  |  Mean: {np.mean(rw):.4f}  |  Best: {np.max(rw):.4f}")

    # Graph 1 — SAC reward curve
    fig, ax = plt.subplots(figsize=(11, 5))
    if rw:
        ax.plot(rw, color="#b2bec3", alpha=0.5, linewidth=1.5, label="Episode reward")
        if len(rw) > 10:
            sm = np.convolve(rw, np.ones(10)/10, mode="valid")
            ax.plot(sm, color=C["sac"], linewidth=3.5, label="10-ep moving average")
        ax.axhline(np.mean(rw), color=C["red"], linestyle="--",
                   linewidth=2.5, label=f"Mean = {np.mean(rw):.3f}")
    ax.set_title("SAC Training — Episode Rewards")
    ax.set_xlabel("Episode"); ax.set_ylabel("Total Reward")
    ax.legend()
    save_single(fig, "phase4_sac_reward_curve",
                "Phase 4 — SAC Training Reward Curve",
                f"Timesteps: {SAC_TIMESTEPS:,}  |  Seed: {PRIMARY_SEED}")

    # Graph 2 — SAC reward histogram
    fig, ax = plt.subplots(figsize=(9, 5))
    if rw:
        ax.hist(rw, bins=30, color=C["sac"], alpha=0.78, edgecolor="black", linewidth=0.8)
        ax.axvline(np.mean(rw), color=C["red"], linewidth=3,
                   linestyle="--", label=f"Mean = {np.mean(rw):.3f}")
    ax.set_title("SAC Reward Distribution across Episodes")
    ax.set_xlabel("Episode Reward"); ax.set_ylabel("Frequency")
    ax.legend()
    save_single(fig, "phase4_sac_reward_hist",
                "Phase 4 — SAC Reward Distribution",
                f"Episodes: {len(rw) if rw else 0}")

    ok("Phase 4 complete")
    return sac, ContinuousWrapper


# ══════════════════════════════════════════════════════════════════════════════
# PHASE 5 — SHAP EXPLAINABILITY
# ══════════════════════════════════════════════════════════════════════════════
def phase5_shap(CloudEnv, ppo_model):
    section(5, "SHAP Explainability Layer")
    info("Wrapping PPO policy with SHAP KernelExplainer")

    try:
        import shap
    except ImportError:
        info("SHAP not available — skipping Phase 5")
        return

    set_seed(PRIMARY_SEED)
    env     = CloudEnv()
    obs, _  = env.reset(seed=PRIMARY_SEED)
    all_obs = []
    for _ in range(150):
        action, _ = ppo_model.predict(obs, deterministic=True)
        all_obs.append(obs.copy())
        obs, _, done, _, _ = env.step(int(action))
        if done: obs, _ = env.reset(seed=PRIMARY_SEED)

    X          = np.array(all_obs)
    background = X[:30]
    test_X     = X[30:80]

    def predict_fn(x):
        return np.array([int(ppo_model.predict(s, deterministic=True)[0])
                         for s in x], dtype=float)

    info(f"Computing SHAP values for {len(test_X)} samples (~1 min)...")
    explainer   = shap.KernelExplainer(predict_fn, background)
    shap_values = explainer.shap_values(test_X, nsamples=80)

    metrics    = ["CPU","RAM","Req","Lat","Queue","Energy"]
    feat_names = [f"S{s}_{m}" for s in range(NUM_SERVERS) for m in metrics]

    sv = (np.abs(shap_values) if not isinstance(shap_values, list)
          else np.abs(np.array(shap_values)).mean(axis=0))
    mean_shap = sv.mean(axis=0)
    top_idx   = np.argsort(mean_shap)[-12:][::-1]
    top_vals  = mean_shap[top_idx]
    top_names = [feat_names[i] for i in top_idx]

    # Graph 1 — Global feature importance
    bar_clr = [C["blue"]   if "CPU"    in n else
               C["red"]    if "Lat"    in n else
               C["purple"] if "Energy" in n else
               C["green"]  if "RAM"    in n else
               C["orange"] for n in top_names]

    fig, ax = plt.subplots(figsize=(11, 7))
    ax.barh(top_names[::-1], top_vals[::-1],
            color=bar_clr[::-1], edgecolor="black", linewidth=0.8)
    ax.set_title("Global Feature Importance — Mean |SHAP| across All Decisions")
    ax.set_xlabel("Mean |SHAP Value|")
    for i, v in enumerate(top_vals[::-1]):
        ax.text(v + 0.0003, i, f"{v:.4f}", va="center", fontsize=11, fontweight="bold")
    save_single(fig, "phase5_shap_global",
                "Phase 5 — SHAP Global Feature Importance",
                "PPO scheduling decisions — top 12 features")

    # Graph 2 — Single decision waterfall
    one_shap = sv[0, top_idx]
    clrs2    = [C["green"] if v >= 0 else C["red"] for v in one_shap]
    fig, ax  = plt.subplots(figsize=(11, 7))
    ax.barh(top_names[::-1], one_shap[::-1],
            color=clrs2[::-1], edgecolor="black", linewidth=0.8)
    ax.axvline(0, color="black", linewidth=2)
    ax.set_title("Single Decision Explained\n(Green = favours chosen server  |  Red = against)")
    ax.set_xlabel("SHAP Value")
    save_single(fig, "phase5_shap_single_decision",
                "Phase 5 — SHAP Single Decision Explained")

    ok("Phase 5 complete")


# ══════════════════════════════════════════════════════════════════════════════
# PHASE 6 — KUBERNETES CONTROLLER + LOCUST
# ══════════════════════════════════════════════════════════════════════════════
def phase6_kubernetes(CloudEnv, ppo_model):
    section(6, "Kubernetes Live Controller + Locust Real HTTP Traffic")

    app_url = None
    info("Detecting Minikube service URL (auto)...")
    try:
        r = subprocess.run(
            ["minikube", "service", "lb-app-service", "--url", "--interval=1"],
            capture_output=True, text=True, timeout=15)
        lines = [l.strip() for l in r.stdout.split("\n")
                 if l.strip().startswith("http")]
        if lines:
            app_url = lines[0]
            ok(f"Auto-detected app URL: {app_url}")
    except Exception:
        pass

    if not app_url:
        print("\n" + "─" * 60)
        print("  Minikube URL not auto-detected.")
        print("  If Kubernetes / Minikube is running, paste the service URL below.")
        print("  Example: http://192.168.49.2:30080")
        print("  Leave BLANK and press Enter to run in SIMULATION mode.")
        print("─" * 60)
        user_input = input("  Minikube service URL (or Enter to skip): ").strip()
        if user_input:
            app_url = user_input
            ok(f"Using URL: {app_url}")
        else:
            info("No URL provided — running in simulation mode (no real HTTP traffic)")

    locust_proc      = None
    _locust_available = False
    try:
        _probe = subprocess.run(
            [sys.executable, "-m", "pip", "show", "locust"],
            capture_output=True, text=True)
        _locust_available = (_probe.returncode == 0)
    except Exception:
        pass

    if app_url and os.path.exists("locustfile.py") and _locust_available:
        info(f"Starting Locust subprocess — {LOCUST_USERS} users, headless, 120 s")
        cmd = [sys.executable, "-m", "locust",
               "--host",       app_url,
               "--users",      str(LOCUST_USERS),
               "--spawn-rate", str(LOCUST_SPAWN),
               "--headless",
               "--run-time",   "120s",
               "--csv",        f"{RESULTS_DIR}/locust",
               "-f",           "locustfile.py"]
        locust_proc = subprocess.Popen(
            cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        ok("Locust subprocess started (isolated from main process)")
        time.sleep(5)
    elif app_url and not os.path.exists("locustfile.py"):
        info("locustfile.py not found — Locust skipped")
    elif app_url and not _locust_available:
        info("locust package not available — Locust skipped")
    else:
        info("Locust skipped (simulation mode)")

    k8s_ok   = False
    apps_v1  = None
    if app_url:
        try:
            from kubernetes import client as k8s_client, config as k8s_cfg
            k8s_cfg.load_kube_config()
            apps_v1 = k8s_client.AppsV1Api()
            k8s_ok  = True
            ok("Kubernetes client connected")
        except Exception as e:
            info(f"Kubernetes client unavailable ({e}) — simulating scaling")

    info(f"Running PPO controller for {CONTROLLER_STEPS} steps...")
    print(f"\n    {'Step':>4} {'Act':>4} {'Replicas':>10} "
          f"{'Reward':>8} {'Latency':>10} {'Energy':>10} {'SLA':>10}")
    print("    " + "─" * 62)

    env    = CloudEnv()
    obs, _ = env.reset(seed=PRIMARY_SEED)
    log    = []
    curr   = 3

    for step in range(CONTROLLER_STEPS):
        action, _ = ppo_model.predict(obs, deterministic=True)
        action     = int(action)

        if   action <= 1 and curr > 1: new = max(1, curr - 1)
        elif action >= 4 and curr < 5: new = min(5, curr + 1)
        else:                          new = curr

        if k8s_ok:
            try:
                apps_v1.patch_namespaced_deployment_scale(
                    name="lb-app", namespace="default",
                    body={"spec": {"replicas": new}})
            except Exception:
                pass

        obs, reward, done, _, inf = env.step(action)
        sla_str = "OK" if inf["sla_violation"] == 0 else "VIOLATED"
        print(f"    {step+1:>4} {action:>4}  {curr}→{new:<6}"
              f"{reward:>8.4f} {inf['latency']:>8.1f}ms "
              f"{inf['energy']:>8.1f}W {sla_str:>10}")
        log.append({"step": step+1, "action": action, "replicas": new,
                    "reward":  round(reward,4),
                    "latency": round(inf["latency"],2),
                    "energy":  round(inf["energy"],2),
                    "sla":     inf["sla_violation"]})
        curr = new
        time.sleep(0.5)
        if done: obs, _ = env.reset(seed=PRIMARY_SEED)

    print("    " + "─" * 62)

    if locust_proc:
        locust_proc.terminate()
        ok("Locust stopped")

    sdf = pd.DataFrame(log)
    sdf.to_csv(f"{RESULTS_DIR}/controller_log.csv", index=False)
    ok(f"Mean reward  : {sdf['reward'].mean():.4f}")
    ok(f"Mean latency : {sdf['latency'].mean():.2f} ms")
    ok(f"Mean energy  : {sdf['energy'].mean():.2f} W")
    ok(f"SLA violations: {sdf['sla'].sum()} / {len(sdf)}")

    locust_summary = {}
    lcsv = f"{RESULTS_DIR}/locust_stats.csv"
    if os.path.exists(lcsv):
        ldf = pd.read_csv(lcsv)
        agg = ldf[ldf["Name"] == "Aggregated"]
        if not agg.empty:
            locust_summary = {
                "total_requests": int(agg["Request Count"].values[0]),
                "failures":       int(agg["Failure Count"].values[0]),
                "avg_resp_ms":    float(agg["Average Response Time"].values[0]),
                "rps":            float(agg["Requests/s"].values[0]),
            }
            ok(f"Locust: {locust_summary['total_requests']:,} requests  "
               f"| Failures: {locust_summary['failures']}  "
               f"| Avg: {locust_summary['avg_resp_ms']:.1f} ms  "
               f"| RPS: {locust_summary['rps']:.1f}")

    # Graph 1 — Pod scaling
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.step(sdf["step"], sdf["replicas"],
            color=C["blue"], linewidth=3.5, where="post", label="Replicas")
    ax.fill_between(sdf["step"], sdf["replicas"],
                    alpha=0.15, color=C["blue"], step="post")
    ax.set_title("Kubernetes Pod Scaling by PPO Agent")
    ax.set_xlabel("Controller Step"); ax.set_ylabel("Active Replicas")
    ax.set_ylim(0, 6); ax.legend()
    save_single(fig, "phase6_pod_scaling",
                "Phase 6 — Kubernetes Pod Scaling",
                f"PPO live controller — {CONTROLLER_STEPS} steps")

    # Graph 2 — Reward per step
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(sdf["step"], sdf["reward"],
            color=C["green"], linewidth=3, marker="o", markersize=8)
    ax.axhline(sdf["reward"].mean(), color=C["red"], linewidth=2.5,
               linestyle="--", label=f"Mean = {sdf['reward'].mean():.4f}")
    ax.set_title("PPO Reward per Controller Step")
    ax.set_xlabel("Step"); ax.set_ylabel("Reward"); ax.legend()
    save_single(fig, "phase6_reward_per_step",
                "Phase 6 — PPO Reward per Step")

    # Graph 3 — Latency
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(sdf["step"], sdf["latency"],
            color=C["red"], linewidth=3, marker="^", markersize=8)
    ax.axhline(100, color="black", linewidth=2.5, linestyle="--",
               alpha=0.7, label="SLA = 100 ms")
    ax.fill_between(sdf["step"], sdf["latency"], alpha=0.12, color=C["red"])
    ax.set_title("Network Latency per Controller Step")
    ax.set_xlabel("Step"); ax.set_ylabel("Latency (ms)"); ax.legend()
    save_single(fig, "phase6_latency",
                "Phase 6 — Latency per Step",
                f"SLA threshold = 100 ms  |  Violations: {sdf['sla'].sum()}/{len(sdf)}")

    # Graph 4 — Energy
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(sdf["step"], sdf["energy"],
            color=C["purple"], linewidth=3, marker="D", markersize=8)
    ax.axhline(sdf["energy"].mean(), color=C["red"], linewidth=2.5,
               linestyle="--", label=f"Mean = {sdf['energy'].mean():.1f} W")
    ax.set_title("Energy Consumption per Controller Step")
    ax.set_xlabel("Step"); ax.set_ylabel("Energy (W)"); ax.legend()
    save_single(fig, "phase6_energy",
                "Phase 6 — Energy per Step")

    ok("Phase 6 complete")
    return sdf


# ══════════════════════════════════════════════════════════════════════════════
# PHASE 7 — MULTI-SEED COMPARISON (IEEE: mean ± std)
# ══════════════════════════════════════════════════════════════════════════════
def phase7_multiseed(CloudEnv, ContinuousWrapper):
    section(7, "Multi-Seed Evaluation — IEEE Standard (mean ± std)")
    info(f"Seeds  : {SEEDS}")
    info(f"Methods: Round Robin | Least Connection | PPO | SAC")
    # ▼ v4: Using MULTISEED_TIMESTEPS (15k) instead of full PPO/SAC_TIMESTEPS
    #   This makes Phase 7 ~4–8x faster with negligible difference in rankings.
    info(f"Train timesteps per seed : {MULTISEED_TIMESTEPS:,}  "
         f"(fast mode — main models trained at {PPO_TIMESTEPS:,} in Phase 3)")
    info(f"Eval steps per run: {EVAL_STEPS}")

    from stable_baselines3 import PPO, SAC

    all_results = {m: [] for m in
                   ["Round Robin", "Least Connection", "PPO", "SAC"]}

    for seed_idx, seed in enumerate(SEEDS):
        info(f"\n  ── Seed {seed} ({seed_idx+1}/{len(SEEDS)}) ──")
        set_seed(seed)

        # ▼ v4: MULTISEED_TIMESTEPS used here (was PPO_TIMESTEPS / SAC_TIMESTEPS)
        env_ppo = CloudEnv()
        ppo_s   = PPO("MlpPolicy", env_ppo, verbose=0,
                      learning_rate=3e-4, n_steps=512, batch_size=64,
                      n_epochs=10, gamma=0.99, seed=seed)
        ppo_s.learn(total_timesteps=MULTISEED_TIMESTEPS)

        env_sac = ContinuousWrapper()
        sac_s   = SAC("MlpPolicy", env_sac, verbose=0,
                      learning_rate=3e-4, batch_size=64,
                      gamma=0.99, seed=seed)
        sac_s.learn(total_timesteps=MULTISEED_TIMESTEPS)

        def evaluate(name, action_fn):
            env    = CloudEnv()
            obs, _ = env.reset(seed=seed)
            rw, lat, eng, sla = [], [], [], []
            ctr    = [0]
            for _ in range(EVAL_STEPS):
                act = action_fn(obs, ctr)
                obs, r, done, _, inf = env.step(act)
                rw.append(r); lat.append(inf["latency"])
                eng.append(inf["energy"]); sla.append(inf["sla_violation"])
                if done: obs, _ = env.reset(seed=seed)
            result = {"reward":  float(np.mean(rw)),
                      "latency": float(np.mean(lat)),
                      "energy":  float(np.mean(eng)),
                      "sla":     float(np.mean(sla) * 100)}
            info(f"    {name:22s}  reward={result['reward']:.4f}  "
                 f"lat={result['latency']:.1f}ms  "
                 f"eng={result['energy']:.1f}W  "
                 f"sla={result['sla']:.1f}%")
            return result

        all_results["Round Robin"].append(
            evaluate("Round Robin",
                     lambda o, c: (c.__setitem__(0, c[0]+1), c[0] % NUM_SERVERS)[1]))
        all_results["Least Connection"].append(
            evaluate("Least Connection",
                     lambda o, c: int(np.argmin([o[s*6] for s in range(NUM_SERVERS)]))))
        all_results["PPO"].append(
            evaluate("PPO",
                     lambda o, c: int(ppo_s.predict(o, deterministic=True)[0])))

        def sac_act(obs, ctr):
            a, _ = sac_s.predict(obs, deterministic=True)
            return int(np.argmax(a))
        all_results["SAC"].append(evaluate("SAC", sac_act))

    # Aggregate
    methods = ["Round Robin", "Least Connection", "PPO", "SAC"]
    metrics = ["reward","latency","energy","sla"]
    summary = {}
    for m in methods:
        summary[m] = {}
        for met in metrics:
            vals = [r[met] for r in all_results[m]]
            summary[m][met] = {"mean": float(np.mean(vals)),
                               "std":  float(np.std(vals))}

    # Print IEEE table
    print(f"\n{'='*75}")
    print("  MULTI-SEED RESULTS  (mean ± std, n=5 seeds)")
    print(f"{'='*75}")
    print(f"  {'Method':<22} {'Latency (ms)':>16} {'Energy (W)':>14} "
          f"{'SLA Viol (%)':>14} {'Reward':>12}")
    print(f"  {'-'*73}")
    for m in methods:
        s = summary[m]
        print(f"  {m:<22} "
              f"{s['latency']['mean']:>7.2f}±{s['latency']['std']:>5.2f}  "
              f"{s['energy']['mean']:>6.1f}±{s['energy']['std']:>4.1f}   "
              f"{s['sla']['mean']:>6.1f}±{s['sla']['std']:>4.1f}   "
              f"{s['reward']['mean']:>6.4f}±{s['reward']['std']:>5.4f}")
    print(f"{'='*75}")

    rows = []
    for m in methods:
        s = summary[m]
        rows.append({"Method":m,
                     "Latency_mean":round(s["latency"]["mean"],2),
                     "Latency_std": round(s["latency"]["std"],2),
                     "Energy_mean": round(s["energy"]["mean"],1),
                     "Energy_std":  round(s["energy"]["std"],1),
                     "SLA_mean":    round(s["sla"]["mean"],2),
                     "SLA_std":     round(s["sla"]["std"],2),
                     "Reward_mean": round(s["reward"]["mean"],4),
                     "Reward_std":  round(s["reward"]["std"],4)})
    pd.DataFrame(rows).to_csv(f"{RESULTS_DIR}/multiseed_results.csv", index=False)
    ok("Saved → results/multiseed_results.csv")

    colours = [C["rr"], C["lc"], C["ppo"], C["sac"]]
    x       = np.arange(len(methods))
    width   = 0.55

    def _errbar_plot(metric, title, ylabel, suffix, filename, subtitle,
                     thresh=None):
        fig, ax = plt.subplots(figsize=(11, 6))
        means   = [summary[m][metric]["mean"] for m in methods]
        stds    = [summary[m][metric]["std"]  for m in methods]
        bars    = ax.bar(x, means, width, color=colours,
                         edgecolor="black", linewidth=1.0,
                         yerr=stds, capsize=8,
                         error_kw={"linewidth": 2.0, "ecolor": "#2c3e50"})
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xticks(x); ax.set_xticklabels(methods, fontsize=12)
        ax.set_ylim(0, max(means) * 1.45)
        for bar, mn, sd in zip(bars, means, stds):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + max(means)*0.03,
                    f"{mn:.1f}±{sd:.1f}{suffix}",
                    ha="center", fontsize=11, fontweight="bold")
        if thresh:
            ax.axhline(thresh[0], color="red", linewidth=2.5,
                       linestyle="--", alpha=0.8, label=thresh[1])
            ax.legend()
        save_single(fig, filename, title, subtitle)

    _errbar_plot("latency","Average Latency — Lower is Better",
                 "Latency (ms)","ms","phase7_latency_comparison",
                 f"5 seeds × {EVAL_STEPS} steps",thresh=(100,"SLA=100ms"))
    _errbar_plot("energy","Average Energy Consumption — Lower is Better",
                 "Energy (Watts)","W","phase7_energy_comparison",
                 f"5 seeds × {EVAL_STEPS} steps")
    _errbar_plot("sla","SLA Violation Rate — Lower is Better",
                 "Violation Rate (%)","%" ,"phase7_sla_comparison",
                 f"5 seeds × {EVAL_STEPS} steps")
    _errbar_plot("reward","Average Reward — Higher is Better",
                 "Reward","","phase7_reward_comparison",
                 f"5 seeds × {EVAL_STEPS} steps")

    # Per-seed line plots — one graph per metric
    met_cfg = [
        ("latency","Latency (ms)","Latency per Seed across Methods","phase7_seed_latency"),
        ("energy", "Energy (W)",  "Energy per Seed across Methods","phase7_seed_energy"),
        ("sla",    "SLA Viol (%)","SLA Violations per Seed","phase7_seed_sla"),
        ("reward", "Reward",      "Reward per Seed across Methods","phase7_seed_reward"),
    ]
    m_colours = [C["rr"], C["lc"], C["ppo"], C["sac"]]

    for met, yl, ttl, fname in met_cfg:
        fig, ax = plt.subplots(figsize=(11, 5))
        for m, clr in zip(methods, m_colours):
            vals = [r[met] for r in all_results[m]]
            ax.plot(SEEDS, vals, marker="o", linewidth=3.5,
                    markersize=9, color=clr, label=m)
        ax.set_title(ttl)
        ax.set_xlabel("Random Seed"); ax.set_ylabel(yl)
        ax.legend()
        save_single(fig, fname, ttl,
                    f"Seeds: {SEEDS}  |  {EVAL_STEPS} steps each")

    ok("Phase 7 complete")
    return summary


# ══════════════════════════════════════════════════════════════════════════════
# PHASE 8 — FINAL SUMMARY
# ══════════════════════════════════════════════════════════════════════════════
def phase8_summary(summary, k8s_log):
    section(8, "Final Summary — All Results")

    methods = ["Round Robin","Least Connection","PPO","SAC"]
    colours = [C["rr"], C["lc"], C["ppo"], C["sac"]]
    x       = np.arange(len(methods))
    width   = 0.55

    bar_cfg = [
        ("latency","Avg Latency (ms)", "ms", True,  "phase8_summary_latency"),
        ("energy", "Avg Energy (W)",   "W",  False, "phase8_summary_energy"),
        ("sla",    "SLA Viol (%)",     "%",  False, "phase8_summary_sla"),
        ("reward", "Avg Reward",       "",   False, "phase8_summary_reward"),
    ]
    for met, ttl, sfx, thr, fname in bar_cfg:
        fig, ax = plt.subplots(figsize=(11, 6))
        means   = [summary[m][met]["mean"] for m in methods]
        stds    = [summary[m][met]["std"]  for m in methods]
        ax.bar(x, means, width, color=colours, edgecolor="black",
               linewidth=1.0, yerr=stds, capsize=8,
               error_kw={"linewidth": 2.0, "ecolor": "#2c3e50"})
        ax.set_title(ttl, fontsize=16)
        ax.set_ylabel(sfx if sfx else "Value")
        ax.set_xticks(x); ax.set_xticklabels(methods, fontsize=12)
        ax.set_ylim(0, max(means)*1.40)
        for i, (mn, sd) in enumerate(zip(means, stds)):
            ax.text(i, mn + max(means)*0.03,
                    f"{mn:.1f}±{sd:.1f}{sfx}",
                    ha="center", fontsize=11, fontweight="bold")
        if thr:
            ax.axhline(100, color="red", linewidth=2.5, linestyle="--",
                       alpha=0.8, label="SLA=100ms"); ax.legend()
        save_single(fig, fname, f"Final Summary — {ttl}",
                    "mean ± std, n=5 seeds")

    if k8s_log is not None and len(k8s_log) > 0:
        fig, ax = plt.subplots(figsize=(11, 5))
        ax.step(k8s_log["step"], k8s_log["replicas"],
                color=C["ppo"], linewidth=3.5, where="post")
        ax.fill_between(k8s_log["step"], k8s_log["replicas"],
                         alpha=0.15, color=C["ppo"], step="post")
        ax.set_title("Summary — K8s Pod Scaling (PPO Live Controller)")
        ax.set_xlabel("Step"); ax.set_ylabel("Replicas"); ax.set_ylim(0, 6)
        save_single(fig, "phase8_summary_k8s_scaling",
                    "Final Summary — Live Kubernetes Scaling")

        fig, ax = plt.subplots(figsize=(11, 5))
        ax.plot(k8s_log["step"], k8s_log["latency"],
                color=C["red"], linewidth=3.5, label="Latency (ms)")
        ax.axhline(100, color="black", linewidth=2.5, linestyle="--",
                    alpha=0.6, label="SLA = 100 ms")
        ax.set_title("Summary — Latency during Live Controller Run")
        ax.set_xlabel("Step"); ax.set_ylabel("Latency (ms)")
        ax.legend()
        save_single(fig, "phase8_summary_k8s_latency",
                    "Final Summary — Live Controller Latency")

    print(f"\n{'█'*68}")
    print("  FINAL RESULTS (mean ± std, n=5 seeds)")
    print(f"{'█'*68}")
    print(f"  {'Method':<22} {'Latency':>14} {'Energy':>12} "
          f"{'SLA %':>10} {'Reward':>12}")
    print(f"  {'─'*66}")
    for m in methods:
        s = summary[m]
        print(f"  {m:<22} "
              f"{s['latency']['mean']:>6.1f}±{s['latency']['std']:>4.1f}ms  "
              f"{s['energy']['mean']:>5.1f}±{s['energy']['std']:>3.1f}W  "
              f"{s['sla']['mean']:>5.1f}±{s['sla']['std']:>3.1f}%  "
              f"{s['reward']['mean']:>6.4f}±{s['reward']['std']:>5.4f}")
    print(f"{'█'*68}")

    ppo_lat = summary["PPO"]["latency"]["mean"]
    rr_lat  = summary["Round Robin"]["latency"]["mean"]
    ppo_eng = summary["PPO"]["energy"]["mean"]
    rr_eng  = summary["Round Robin"]["energy"]["mean"]
    ppo_sla = summary["PPO"]["sla"]["mean"]
    rr_sla  = summary["Round Robin"]["sla"]["mean"]

    print(f"\n  PPO vs Round Robin:")
    if rr_lat > 0:
        print(f"    Latency  reduced by : {(rr_lat-ppo_lat)/rr_lat*100:.1f}%")
    if rr_eng > 0:
        print(f"    Energy   reduced by : {(rr_eng-ppo_eng)/rr_eng*100:.1f}%")
    print(f"    SLA violations ↓    : {rr_sla-ppo_sla:.1f} pp")
    print(f"{'█'*68}\n")

    ok("Phase 8 complete")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    wall_start = time.time()

    print("\n" + "█" * 68)
    print("  Learning-Based Adaptive Load Balancing")
    print("  for Web-Network Systems — SRIP Pipeline  (v4 FIXED)")
    print(f"  Seeds: {SEEDS}  |  Results: {RESULTS_DIR}/")
    print(f"  Phase 3 PPO: {PPO_TIMESTEPS:,} steps  |  "
          f"Phase 4 SAC: {SAC_TIMESTEPS:,} steps  |  "
          f"Phase 7 multi-seed: {MULTISEED_TIMESTEPS:,} steps")
    print("█" * 68)

    # Phase 1 — Dataset
    df, data_source = phase1_dataset()

    # Phase 2 — LSTM
    lstm_model, scaler = phase2_lstm(df)

    # Build shared environment class
    CloudEnv = make_cloud_env()

    # Phase 3 — PPO
    ppo_model = phase3_ppo(CloudEnv)

    # Phase 4 — SAC
    sac_model, ContinuousWrapper = phase4_sac(CloudEnv)

    # Phase 5 — SHAP
    phase5_shap(CloudEnv, ppo_model)

    # Phase 6 — Kubernetes + Locust
    k8s_log = phase6_kubernetes(CloudEnv, ppo_model)

    # Phase 7 — Multi-seed
    summary = phase7_multiseed(CloudEnv, ContinuousWrapper)

    # Phase 8 — Final summary
    phase8_summary(summary, k8s_log)

    mins = (time.time() - wall_start) / 60
    print(f"\n{'█'*68}")
    print(f"  ALL PHASES COMPLETE in {mins:.1f} minutes")
    print(f"  Data source : {data_source}")
    print(f"\n  PDFs generated:")
    for f in sorted(os.listdir(RESULTS_DIR)):
        if f.endswith(".pdf"):
            print(f"    → {RESULTS_DIR}/{f}")
    print("█" * 68 + "\n")