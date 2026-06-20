from kubernetes import client, config
from stable_baselines3 import PPO
from models.cloud_env import CloudEnv
import numpy as np
import time

# Load kubeconfig
config.load_kube_config()
apps_v1 = client.AppsV1Api()

# Load trained PPO
env   = CloudEnv()
model = PPO.load("models/ppo_cloud_agent")

def get_current_replicas():
    dep = apps_v1.read_namespaced_deployment(
        name="lb-app",
        namespace="default"
    )
    return dep.spec.replicas

def scale_deployment(replicas):
    apps_v1.patch_namespaced_deployment_scale(
        name="lb-app",
        namespace="default",
        body={"spec": {"replicas": replicas}}
    )
    print(f"  Scaled to {replicas} replicas")

def run_controller(steps=20):
    print("Starting PPO Kubernetes Controller...")
    print("="*55)
    obs, _ = env.reset()

    for step in range(steps):
        # PPO decides action
        action, _ = model.predict(obs, deterministic=True)
        action     = int(action)

        # Get current replica count
        current = get_current_replicas()

        # Map action to scaling decision
        if action <= 1 and current > 1:
            new_replicas = max(1, current - 1)
        elif action >= 4 and current < 5:
            new_replicas = min(5, current + 1)
        else:
            new_replicas = current

        print(f"Step {step+1:02d}: Action={action} | "
              f"Replicas: {current} → {new_replicas}")

        scale_deployment(new_replicas)

        obs, reward, done, _, info = env.step(action)

        print(f"  Reward={reward:.4f} | "
              f"Latency={info['latency']:.1f}ms | "
              f"Energy={info['energy']:.1f}W | "
              f"SLA={'OK' if info['sla_violation']==0 else 'VIOLATED'}")

        time.sleep(2)

        if done:
            obs, _ = env.reset()

    print("="*55)
    print("Controller finished.")
    print("\nFinal pod count:")

if __name__ == "__main__":
    run_controller(steps=20)