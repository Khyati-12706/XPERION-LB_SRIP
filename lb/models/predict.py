import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler

# Load data
df = pd.read_csv("data/cluster_data.csv")

features = ["cpu","ram","requests","latency","queue_length"]

data=df[features].values

# Scale
scaler=MinMaxScaler()
scaled=scaler.fit_transform(data)

sequence_length=10

# Define same model
class LSTMModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.lstm=nn.LSTM(
            input_size=5,
            hidden_size=64,
            batch_first=True
        )

        self.fc1=nn.Linear(64,32)
        self.fc2=nn.Linear(32,1)

    def forward(self,x):
        out,(hidden,cell)=self.lstm(x)

        out=hidden[-1]
        out=torch.relu(self.fc1(out))
        out=self.fc2(out)

        return out

model=LSTMModel()
model.load_state_dict(torch.load("models/lstm_model.pth"))
model.eval()

# Last sequence
last_sequence=scaled[-sequence_length:]

X=torch.tensor(
    np.array([last_sequence]),
    dtype=torch.float32
)

prediction=model(X).item()

print(f"Predicted CPU Load: {prediction:.4f}")

# Autoscaling logic
if prediction > 0.75:
    print("Scale UP: Increase replicas")
elif prediction < 0.30:
    print("Scale DOWN: Reduce replicas")
else:
    print("Maintain current replicas")