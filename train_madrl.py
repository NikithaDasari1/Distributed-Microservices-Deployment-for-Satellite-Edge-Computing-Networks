import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

# --- 1. Define the Global Reward Function ---
def calculate_global_reward(row):
    """
    Reward = (Throughput/Latency) - (Power Penalty)
    High latency or Low power results in a negative reward.
    """
    latency_penalty = row['isl_latency_ms'] * 0.5
    power_bonus = row['power_level'] * 0.2
    load_penalty = row['cpu_usage'] * 0.3 if row['cpu_usage'] > 80 else 0
    
    # Global Reward Signal (Rt)
    return (100 - latency_penalty + power_bonus) - load_penalty

# --- 2. The MADQN Model ---
class SatelliteAgent(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(SatelliteAgent, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim) # Actions: Deploy, Migrate, Delete, Idle
        )

    def forward(self, x):
        return self.network(x)

# --- 3. Training Loop ---
def train_from_csv(file_path):
    df = pd.read_csv(file_path)
    
    # State: [CPU, Mem, Power, Latency]
    states = df[['cpu_usage', 'mem_usage', 'power_level', 'isl_latency_ms']].values
    rewards = df.apply(calculate_global_reward, axis=1).values
    
    # Initialize Agent
    agent = SatelliteAgent(state_dim=4, action_dim=4)
    optimizer = optim.Adam(agent.parameters(), lr=0.001)
    criterion = nn.MSELoss()

    print("Starting MADRL Training Session...")
    
    for epoch in range(10): # Simulate 10 training epochs
        total_loss = 0
        for i in range(len(states)):
            state_tensor = torch.FloatTensor(states[i])
            reward_target = torch.FloatTensor([rewards[i]])
            
            # Predict Q-values
            q_values = agent(state_tensor)
            best_q = torch.max(q_values).unsqueeze(0)
            
            # Optimization step
            loss = criterion(best_q, reward_target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
        print(f"Epoch {epoch+1} | Avg Loss: {total_loss/len(states):.4f}")

    # Save the trained model for the Flask App
    torch.save(agent.state_dict(), 'satellite_model.pth')
    print("Model saved as satellite_model.pth")

if __name__ == "__main__":
    train_from_csv('satellite_data.csv')