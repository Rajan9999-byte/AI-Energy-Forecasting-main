import pandas as pd
import numpy as np
import os

def generate_energy_data(filepath="data/energy_consumption.csv"):
    print("Generating simulated corporate energy data...")
    
    # Create 1 year of hourly timestamps
    dates = pd.date_range(start="2023-01-01", end="2023-12-31 23:00:00", freq="H")
    
    # Base energy load (e.g., 500 kW)
    base_load = 500 
    
    # Simulate data
    consumption = []
    for dt in dates:
        # Daily seasonality (higher during day, lower at night)
        daily_factor = np.sin(dt.hour * (2 * np.pi / 24) - (np.pi / 2)) * 200
        
        # Weekly seasonality (lower on weekends)
        weekend_penalty = -150 if dt.weekday() >= 5 else 0
        
        # Random noise (machinery turning on/off)
        noise = np.random.normal(0, 30)
        
        total_load = base_load + daily_factor + weekend_penalty + noise
        consumption.append(max(total_load, 100)) # Prevent negative energy
        
    df = pd.DataFrame({"Timestamp": dates, "Energy_kWh": consumption})
    
    # Ensure directory exists
    os.makedirs("data", exist_ok=True)
    df.to_csv(filepath, index=False)
    print(f"Dataset generated successfully at {filepath}!")

if __name__ == "__main__":
    generate_energy_data()