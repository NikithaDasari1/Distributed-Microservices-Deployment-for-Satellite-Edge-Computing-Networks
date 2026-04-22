import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from flask import Flask, render_template, request, redirect, url_for, flash
from datetime import datetime, timedelta
import random
import io

app = Flask(__name__)
app.secret_key = "satellite_secret"

# [Insert SatelliteAgent Class Here]

# --- MADRL SIMULATION CORE ---
class MADQN(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(MADQN, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, action_dim)
        )

    def forward(self, x):
        return self.fc(x)

# Mock Environment Data
satellites = [
    {"id": "SAT-01", "cpu": 45, "mem": 30, "latency": 12, "tasks": 5},
    {"id": "SAT-02", "cpu": 80, "mem": 70, "latency": 45, "tasks": 12},
    {"id": "SAT-03", "cpu": 20, "mem": 15, "latency": 8, "tasks": 2},
]
# --- ADD THIS TO app.py ---
class SatelliteAgent(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(SatelliteAgent, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim)    
        )

    def forward(self, x):
        return self.network(x)
# ---------------------------

# Then your existing code will work:
model = SatelliteAgent(4, 4)
model.load_state_dict(torch.load('satellite_model.pth'))
model.eval()
# --- ROUTES ---

@app.route('/')
def index():
    return redirect(url_for('login'))

@app.route('/register', methods=['GET', 'POST'])
def register():
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        return redirect(url_for('dashboard'))
    return render_template('login.html')

def get_madrl_logs():
    reasons = [
        "High ISL Latency detected (45ms). Initiating migration to nearest neighbor.",
        "CPU Load > 80%. Offloading microservice to SAT-03.",
        "Power Level Critical (15%). Terminating non-essential background tasks.",
        "Optimal Service Chain health detected. Maintaining current deployment.",
        "Link to Ground Station stable. Synchronizing service state."
    ]
    # Return 5 random recent logs
    return [
        {"time": (datetime.now() - timedelta(seconds=i*10)).strftime('%H:%M:%S'), 
         "sat": f"SAT-0{random.randint(1,5)}", 
         "msg": random.choice(reasons)} 
        for i in range(5)
    ]

@app.route('/dashboard')
def dashboard():
    # 1. Get real-time logs (The helper function we created earlier)
    logs = get_madrl_logs()
    
    # 2. Prepare the state for the MADRL Agent (SAT-01 as an example)
    # State: [CPU, Mem, Power, Latency]
    current_sat = satellites[0]
    state_vector = [current_sat['cpu'], current_sat['mem'], 95, current_sat['latency']]
    
    # 3. Predict Action using the MADQN Model
    try:
        state_tensor = torch.FloatTensor(state_vector)
        with torch.no_grad():
            prediction = model(state_tensor)
            action_idx = torch.argmax(prediction).item()
        
        actions = ["Deploy Service", "Migrate to Neighbor", "Terminate Task", "Maintain State"]
        suggested_action = actions[action_idx]
    except Exception as e:
        print(f"MADRL Prediction Error: {e}")
        suggested_action = "Maintain State (Manual Override)"

    # 4. Render the page with ALL required variables
    return render_template('dashboard.html', 
                           sats=satellites, 
                           action=suggested_action, 
                           logs=logs)


import io

# Add a global variable to hold the data (initially empty or mock)
current_df = None

@app.route('/upload', methods=['GET', 'POST'])
def upload():
    global current_df
    if request.method == 'POST':
        file = request.files.get('dataset')
        if file and file.filename.endswith('.csv'):
            stream = io.StringIO(file.stream.read().decode("UTF8"), newline=None)
            current_df = pd.read_csv(stream)
            
            # Trigger Training logic here if needed
            flash(f"Successfully processed {len(current_df)} records. Reports updated.")
            return redirect(url_for('reports'))
    return render_template('upload.html')

'''@app.route('/reports')
def reports():
    global current_df
    
    # If no data uploaded, generate some default view data
    if current_df is None:
        labels = ["SAT-01", "SAT-02", "SAT-03", "SAT-04", "SAT-05"]
        latency = [20, 35, 15, 25, 30]
        reward_trend = [0, 2, 5, 8, 12, 20]
        resource_usage = [40, 60, 30, 50, 45]
    else:
        # Calculate real metrics from the uploaded CSV
        labels = current_df['satellite_id'].unique().tolist()
        # Get average latency per satellite
        latency = current_df.groupby('satellite_id')['isl_latency_ms'].mean().tolist()
        # Calculate Reward Trend (Mocking a convergence over the 'timestamp' steps)
        reward_trend = [round(calculate_global_reward(row), 2) for _, row in current_df.head(10).iterrows()]
        # Get average CPU usage per satellite
        resource_usage = current_df.groupby('satellite_id')['cpu_usage'].mean().tolist()

    viz_data = {
        "labels": labels,
        "latency": latency,
        "reward_trend": reward_trend,
        "resource_usage": resource_usage
    }
    return render_template('reports.html', data=viz_data)'''
# --- ADD THIS TO app.py ---
def calculate_global_reward(row):
    """
    Proposed MADRL Reward Logic:
    Balances Latency reduction vs. Resource conservation.
    """
    # 1. Latency Penalty (Inverse)
    latency_penalty = row['isl_latency_ms'] * 0.5
    
    # 2. Resource Bonus (Staying within healthy limits)
    power_bonus = row['power_level'] * 0.2
    
    # 3. Overload Penalty
    load_penalty = row['cpu_usage'] * 0.3 if row['cpu_usage'] > 80 else 0
    
    # Global Signal (shared across agents)
    return (100 - latency_penalty + power_bonus) - load_penalty
# ---------------------------
def calculate_success_rate(df):
    """
    A deployment is successful if:
    1. CPU usage < 90%
    2. ISL Latency < 50ms
    """
    total = len(df)
    if total == 0: return 0
    
    # Filter for successful states
    successes = df[(df['cpu_usage'] < 90) & (df['isl_latency_ms'] < 50)]
    return round((len(successes) / total) * 100, 2)

@app.route('/reports')
def reports():
    global current_df
    
    # --- PRE-DEFINE DEFAULTS TO PREVENT NameError ---
    labels = ["SAT-01", "SAT-02", "SAT-03", "SAT-04", "SAT-05"]
    latency = [20, 35, 15, 25, 30]
    reward_trend = [10, 15, 25, 40, 60]
    resource_usage = [45, 75, 25, 55, 40]
    success_rate = 85.0

    # --- UPDATE WITH UPLOADED DATA IF IT EXISTS ---
    if current_df is not None:
        try:
            # Extract unique satellite IDs
            labels = current_df['satellite_id'].unique().tolist()
            
            # Calculate Average Latency per Satellite
            latency = current_df.groupby('satellite_id')['isl_latency_ms'].mean().tolist()
            
            # Calculate Reward Trend (using the function we defined earlier)
            reward_trend = [round(calculate_global_reward(row), 2) for _, row in current_df.head(15).iterrows()]
            
            # Calculate Average Resource Usage
            resource_usage = current_df.groupby('satellite_id')['cpu_usage'].mean().tolist()
            
            # Calculate Success Rate
            success_rate = calculate_success_rate(current_df)
        except Exception as e:
            print(f"Error processing uploaded data: {e}")
            # Fallback to defaults already set above

    # Construct the dictionary for the frontend
    viz_data = {
        "labels": labels,
        "latency": latency,
        "reward_trend": reward_trend,
        "resource_usage": resource_usage,
        "success_rate": success_rate
    }
    
    return render_template('reports.html', data=viz_data)
if __name__ == '__main__':
    app.run(debug=True)