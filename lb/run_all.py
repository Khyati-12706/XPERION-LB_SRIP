"""
run_all.py — Starts everything with one command
Locust traffic + PPO controller + live monitoring
"""

import subprocess
import threading
import time
import os
import sys
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

# ── Config ─────────────────────────────────────────────────────
LOCUST_USERS      = 100
LOCUST_SPAWN_RATE = 10
CONTROLLER_STEPS  = 30
RESULTS_DIR       = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

# ══════════════════════════════════════════════════════════════
# STEP 1 — Get Minikube URL automatically
# ══════════════════════════════════════════════════════════════
def get_minikube_url():
    print("Getting Minikube service URL...")
    try:
        result = subprocess.run(
            ["minikube", "service", "lb-app-service",
             "--url", "--interval=1"],
            capture_output=True, text=True, timeout=15
        )
        lines = [l.strip() for l in result.stdout.split("\n")
                 if l.strip().startswith("http")]
        if lines:
            url = lines[0]
            print(f"  App URL: {url}")
            return url
    except Exception as e:
        print(f"  Could not get URL automatically: {e}")

    # fallback — ask user
    url = input("  Paste your minikube URL here: ").strip()
    return url


# ══════════════════════════════════════════════════════════════
# STEP 2 — Start Locust in background thread
# ══════════════════════════════════════════════════════════════
def start_locust(host_url):
    print(f"\nStarting Locust → {host_url}")
    print(f"  Users: {LOCUST_USERS} | Spawn rate: {LOCUST_SPAWN_RATE}/sec")

    cmd = [
        sys.executable, "-m", "locust",
        "--host",           host_url,
        "--users",          str(LOCUST_USERS),
        "--spawn-rate",     str(LOCUST_SPAWN_RATE),
        "--headless",                    # no browser needed
        "--run-time",       "120s",      # run for 2 minutes
        "--csv",            f"{RESULTS_DIR}/locust",
        "--logfile",        f"{RESULTS_DIR}/locust.log",
        "-f",               "locustfile.py"
    ]

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE
    )
    print("  Locust running in background (headless mode)")
    print(f"  Results will be saved to {RESULTS_DIR}/locust_stats.csv")
    return proc


# ══════════════════════════════════════════════════════════════
# STEP 3 — PPO Kubernetes Controller
# ══════════════════════════════════════════════════════════════
def run_ppo_controller():
    from kubernetes import client, config as k8s_config
    from stable_baselines3 import PPO
    from models.cloud_env import CloudEnv

    print(f"\nStarting PPO Controller ({CONTROLLER_STEPS} steps)...")
    print("─" * 65)
    print(f"  {'Step':>4} {'Action':>6} {'Replicas':>10} "
          f"{'Reward':>8} {'Latency':>10} {'Energy':>10} {'SLA':>8}")
    print("─" * 65)

    k8s_config.load_kube_config()
    apps_v1 = client.AppsV1Api()

    env   = CloudEnv()
    model = PPO.load("models/ppo_cloud_agent")
    obs, _ = env.reset(seed=42)

    steps_log = []
    current_replicas = 3

    for step in range(CONTROLLER_STEPS):
        action, _ = model.predict(obs, deterministic=True)
        action     = int(action)

        # Scaling decision
        if action <= 1 and current_replicas > 1:
            new_rep = max(1, current_replicas - 1)
        elif action >= 4 and current_replicas < 5:
            new_rep = min(5, current_replicas + 1)
        else:
            new_rep = current_replicas

        # Apply to Kubernetes
        try:
            apps_v1.patch_namespaced_deployment_scale(
                name="lb-app", namespace="default",
                body={"spec": {"replicas": new_rep}}
            )
        except Exception as e:
            print(f"  K8s error: {e}")

        obs, reward, done, _, info = env.step(action)
        sla = "OK" if info["sla_violation"] == 0 else "VIOLATED"

        print(f"  {step+1:>4} {action:>6} "
              f"  {current_replicas}→{new_rep:<6} "
              f"{reward:>8.4f} "
              f"{info['latency']:>8.1f}ms "
              f"{info['energy']:>8.1f}W "
              f"{sla:>8}")

        steps_log.append({
            "step":     step + 1,
            "action":   action,
            "replicas": new_rep,
            "reward":   round(reward, 4),
            "latency":  round(info["latency"], 2),
            "energy":   round(info["energy"],  2),
            "sla":      info["sla_violation"]
        })

        current_replicas = new_rep
        time.sleep(2)

        if done:
            obs, _ = env.reset(seed=42)

    print("─" * 65)
    return pd.DataFrame(steps_log)


# ══════════════════════════════════════════════════════════════
# STEP 4 — Live Pod Monitor (runs in background thread)
# ══════════════════════════════════════════════════════════════
def monitor_pods(stop_event):
    from kubernetes import client, config as k8s_config
    k8s_config.load_kube_config()
    v1 = client.CoreV1Api()

    while not stop_event.is_set():
        try:
            pods = v1.list_namespaced_pod("default")
            running = sum(
                1 for p in pods.items
                if p.status.phase == "Running"
            )
            total = len(pods.items)
            print(f"  [Monitor] Pods: {running}/{total} Running", 
                  end="\r")
        except:
            pass
        time.sleep(3)


# ══════════════════════════════════════════════════════════════
# STEP 5 — Save Results and Plots
# ══════════════════════════════════════════════════════════════
def save_results(steps_df, locust_proc):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Stop Locust
    if locust_proc:
        locust_proc.terminate()
        print("\n  Locust stopped")

    # Save controller log
    steps_df.to_csv(f"{RESULTS_DIR}/controller_log.csv", index=False)

    # ── PDF: Live Run Results ──────────────────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    fig.suptitle(
        "Live Run — PPO Controller on Kubernetes with Real HTTP Traffic",
        fontsize=14, fontweight="bold"
    )

    # Plot 1 — Replicas over time
    axes[0,0].step(steps_df["step"], steps_df["replicas"],
                   color="#2980b9", linewidth=2, where="post")
    axes[0,0].fill_between(steps_df["step"], steps_df["replicas"],
                            alpha=0.2, color="#2980b9", step="post")
    axes[0,0].set_title("Pod Scaling Decisions by PPO Agent",
                         fontsize=12, fontweight="bold")
    axes[0,0].set_xlabel("Controller Step")
    axes[0,0].set_ylabel("Number of Replicas")
    axes[0,0].set_ylim(0, 6)
    axes[0,0].grid(alpha=0.3)

    # Plot 2 — Reward
    axes[0,1].plot(steps_df["step"], steps_df["reward"],
                   color="#27ae60", linewidth=2,
                   marker="o", markersize=5)
    axes[0,1].axhline(steps_df["reward"].mean(),
                       color="red", linestyle="--",
                       label=f"Mean = {steps_df['reward'].mean():.4f}")
    axes[0,1].set_title("PPO Agent Reward per Step",
                         fontsize=12, fontweight="bold")
    axes[0,1].set_xlabel("Controller Step")
    axes[0,1].set_ylabel("Reward")
    axes[0,1].legend()
    axes[0,1].grid(alpha=0.3)

    # Plot 3 — Latency
    axes[1,0].plot(steps_df["step"], steps_df["latency"],
                   color="#e74c3c", linewidth=2,
                   marker="^", markersize=5)
    axes[1,0].axhline(100, color="black", linestyle="--",
                       alpha=0.6, label="SLA = 100ms")
    axes[1,0].fill_between(steps_df["step"], steps_df["latency"],
                            alpha=0.15, color="#e74c3c")
    axes[1,0].set_title("Latency per Step",
                         fontsize=12, fontweight="bold")
    axes[1,0].set_xlabel("Controller Step")
    axes[1,0].set_ylabel("Latency (ms)")
    axes[1,0].legend()
    axes[1,0].grid(alpha=0.3)

    # Plot 4 — Energy
    axes[1,1].plot(steps_df["step"], steps_df["energy"],
                   color="#8e44ad", linewidth=2,
                   marker="D", markersize=5)
    axes[1,1].axhline(steps_df["energy"].mean(),
                       color="red", linestyle="--",
                       label=f"Mean = {steps_df['energy'].mean():.1f}W")
    axes[1,1].set_title("Energy Consumption per Step",
                         fontsize=12, fontweight="bold")
    axes[1,1].set_xlabel("Controller Step")
    axes[1,1].set_ylabel("Energy (Watts)")
    axes[1,1].legend()
    axes[1,1].grid(alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(f"{RESULTS_DIR}/live_run_results.pdf",
                format="pdf", dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  Saved → {RESULTS_DIR}/live_run_results.pdf")

    # ── Print Summary ──────────────────────────────────────────
    print("\n" + "=" * 65)
    print("  LIVE RUN SUMMARY")
    print("=" * 65)
    print(f"  Total steps:        {len(steps_df)}")
    print(f"  Mean reward:        {steps_df['reward'].mean():.4f}")
    print(f"  Mean latency:       {steps_df['latency'].mean():.2f} ms")
    print(f"  Mean energy:        {steps_df['energy'].mean():.2f} W")
    print(f"  SLA violations:     {steps_df['sla'].sum()} / "
          f"{len(steps_df)} steps")
    print(f"  Scale UP events:    "
          f"{(steps_df['action'] >= 4).sum()}")
    print(f"  Scale DOWN events:  "
          f"{(steps_df['action'] <= 1).sum()}")
    print(f"  Maintain events:    "
          f"{((steps_df['action'] > 1) & (steps_df['action'] < 4)).sum()}")
    print("=" * 65)

    # Load Locust CSV if available
    locust_csv = f"{RESULTS_DIR}/locust_stats.csv"
    if os.path.exists(locust_csv):
        ldf = pd.read_csv(locust_csv)
        agg = ldf[ldf["Name"] == "Aggregated"]
        if not agg.empty:
            print("\n  REAL HTTP TRAFFIC RESULTS (Locust):")
            print(f"  Total requests:     "
                  f"{agg['Request Count'].values[0]}")
            print(f"  Failure rate:       "
                  f"{agg['Failure Count'].values[0]} failures")
            print(f"  Avg response time:  "
                  f"{agg['Average Response Time'].values[0]:.1f} ms")
            print(f"  RPS:                "
                  f"{agg['Requests/s'].values[0]:.1f}")
        print("=" * 65)


# ══════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("\n" + "█" * 65)
    print("  LEARNING-BASED ADAPTIVE LOAD BALANCING")
    print("  Live Run — Locust + PPO + Kubernetes Together")
    print("█" * 65)

    # Step 1 — Get URL
    url = get_minikube_url()

    # Step 2 — Start Locust in background
    locust_proc = start_locust(url)
    print("  Waiting 5 seconds for Locust to warm up...")
    time.sleep(5)

    # Step 3 — Start pod monitor in background thread
    stop_event  = threading.Event()
    monitor_thread = threading.Thread(
        target=monitor_pods,
        args=(stop_event,),
        daemon=True
    )
    monitor_thread.start()

    # Step 4 — Run PPO controller
    steps_df = run_ppo_controller()

    # Step 5 — Stop monitor + save results
    stop_event.set()
    save_results(steps_df, locust_proc)

    print("\n  Done! Open results/live_run_results.pdf")
    print("█" * 65 + "\n")
    