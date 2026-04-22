import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

def generate_satellite_dataset(rows=200):
    sats = ['SAT-01', 'SAT-02', 'SAT-03', 'SAT-04', 'SAT-05']
    sfcs = ['SFC-001', 'SFC-002', 'SFC-003']
    
    data = []
    start_time = datetime(2026, 3, 20, 10, 0, 0)

    for i in range(rows):
        timestamp = start_time + timedelta(minutes=i * 5)
        for sat in sats:
            # Simulate orbital resource patterns
            # Higher CPU/Mem usage occasionally to simulate heavy processing
            cpu = round(np.random.normal(50, 15), 2)
            cpu = max(10, min(95, cpu)) 
            
            mem = round(np.random.normal(40, 10), 2)
            mem = max(5, min(90, mem))
            
            # Power slowly depletes or fluctuates based on solar cycle
            power = round(90 - (i * 0.1) + random.uniform(-2, 2), 2)
            power = max(5, power)

            # ISL Latency: Lower is better for service chaining
            latency = round(random.uniform(5, 50), 2)
            
            # Randomly assign a satellite to an active Service Function Chain
            active_sfc = random.choice(sfcs)
            
            # Tasks count correlates with CPU
            tasks = int(cpu // 10) + random.randint(0, 3)

            data.append([
                timestamp.strftime('%Y-%m-%d %H:%M:%S'),
                sat, cpu, mem, power, latency, active_sfc, tasks
            ])

    columns = [
        'timestamp', 'satellite_id', 'cpu_usage', 'mem_usage', 
        'power_level', 'isl_latency_ms', 'active_sfc_id', 'tasks_count'
    ]
    
    df = pd.DataFrame(data, columns=columns)
    df.to_csv('satellite_data.csv', index=False)
    print(f"Successfully generated 'satellite_data.csv' with {len(df)} records.")

if __name__ == "__main__":
    generate_satellite_dataset()