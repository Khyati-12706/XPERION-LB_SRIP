import shap
import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from models.cloud_env import CloudEnv

# Load environment and trained model
env = CloudEnv()
model = PPO.load("models/ppo_cloud_agent")

# Collect sample observations
obs, _ = env.reset()

samples=[]

for _ in range(100):
    action,_ = model.predict(obs)
    samples.append(obs)
    obs,reward,done,_,info=env.step(int(action))

    if done:
        obs,_=env.reset()

X=np.array(samples)

# Prediction function
def predict_fn(x):
    actions=[]

    for state in x:
        action,_=model.predict(state)
        actions.append(action)

    return np.array(actions)

print("Generating SHAP explanations...")

explainer=shap.KernelExplainer(
    predict_fn,
    X[:20]
)

shap_values=explainer.shap_values(
    X[:50]
)

plt.figure()
shap.summary_plot(
    shap_values,
    X[:50],
    show=False
)

plt.savefig(
    "results/shap_summary.png",
    dpi=150,
    bbox_inches="tight"
)

print("Saved SHAP plot")