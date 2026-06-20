import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split

# Load dataset
df = pd.read_csv("data/cluster_data.csv")

features = ["cpu","ram","requests","latency","queue_length"]

data = df[features].values

# Normalize
scaler = MinMaxScaler()
scaled = scaler.fit_transform(data)

sequence_length = 10

X=[]
y=[]

for i in range(len(scaled)-sequence_length):
    X.append(scaled[i:i+sequence_length])
    y.append(scaled[i+sequence_length][0])

X=np.array(X)
y=np.array(y)

X_train,X_test,y_train,y_test=train_test_split(
    X,y,test_size=0.2,random_state=42
)

X_train=torch.tensor(X_train,dtype=torch.float32)
y_train=torch.tensor(y_train,dtype=torch.float32)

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

criterion=nn.MSELoss()
optimizer=torch.optim.Adam(model.parameters(),lr=0.001)

epochs=10

for epoch in range(epochs):

    outputs=model(X_train).squeeze()

    loss=criterion(outputs,y_train)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    print(f"Epoch {epoch+1}/{epochs}, Loss={loss.item():.4f}")

torch.save(model.state_dict(),"models/lstm_model.pth")

print("Model saved")