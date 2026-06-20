import shap
import numpy as np
from stable_baselines3 import PPO
from models.cloud_env import CloudEnv
import matplotlib.pyplot as plt

print("Loading environment...")
env = CloudEnv()

print("Loading trained PPO model...")
model = PPO.load("models/ppo_cloud_agent")

obs, _ = env.reset()

# Create background samples
background = np.array([
    env.observation_space.sample()
    for _ in range(50)
])

# Prediction wrapper
def predict_fn(x):
    predictions = []

    for state in x:
        action, _ = model.predict(state, deterministic=True)
        predictions.append(action)

    return np.array(predictions)

print("Computing SHAP values...")

explainer = shap.KernelExplainer(
    predict_fn,
    background
)

sample = obs.reshape(1, -1)

shap_values = explainer.shap_values(
    sample,
    nsamples=100
)

plt.figure()
shap.summary_plot(
    shap_values,
    sample,
    show=False
)

plt.savefig(
    "results/shap_explanation.png",
    dpi=150
)

print("Saved → results/shap_explanation.png")