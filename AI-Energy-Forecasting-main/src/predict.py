import pandas as pd
import numpy as np  # <-- ADDED THIS LINE
import joblib
from train import create_features

def simulate_future_forecast():
    print("Loading saved model...")
    model = joblib.load("models/rf_energy_model.pkl")
    
    # Simulate a request for tomorrow's forecast (e.g., Jan 1st, 2024)
    future_dates = pd.date_range(start="2024-01-01", end="2024-01-01 23:00:00", freq="H")
    future_df = pd.DataFrame({"Timestamp": future_dates})
    
    # Apply the exact same feature engineering
    features_df = create_features(future_df)
    X_future = features_df[['Hour', 'DayOfWeek', 'Month', 'Is_Weekend']]
    
    # Make Predictions
    predictions = model.predict(X_future)
    future_df['Predicted_kWh'] = np.round(predictions, 2)
    
    print("\n--- ⚡ TOMORROW'S ENERGY FORECAST (First 5 Hours) ---")
    print(future_df[['Timestamp', 'Predicted_kWh']].head())
    
    # Save predictions
    future_df.to_csv("outputs/future_predictions.csv", index=False)
    print("\nFull forecast saved to outputs/future_predictions.csv")

if __name__ == "__main__":
    simulate_future_forecast()