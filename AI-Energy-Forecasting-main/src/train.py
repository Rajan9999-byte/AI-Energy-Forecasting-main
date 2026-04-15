import pandas as pd
import numpy as np
import os
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def create_features(df):
    """Extracts date/time features from the timestamp."""
    df = df.copy()
    df['Timestamp'] = pd.to_datetime(df['Timestamp'])
    df['Hour'] = df['Timestamp'].dt.hour
    df['DayOfWeek'] = df['Timestamp'].dt.dayofweek
    df['Month'] = df['Timestamp'].dt.month
    df['Is_Weekend'] = (df['DayOfWeek'] >= 5).astype(int)
    return df

def train_model():
    print("Loading data...")
    df = pd.read_csv("data/energy_consumption.csv")
    
    print("Engineering features...")
    df = create_features(df)
    
    # Define Input (X) and Output (y)
    X = df[['Hour', 'DayOfWeek', 'Month', 'Is_Weekend']]
    y = df['Energy_kWh']
    
    # Split data chronologically (train on past, test on future)
    # Using last 20% (approx 2.5 months) as test data
    split_index = int(len(df) * 0.8)
    X_train, X_test = X[:split_index], X[split_index:]
    y_train, y_test = y[:split_index], y[split_index:]
    
    print("Training Random Forest Model...")
    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    
    print("Evaluating Model...")
    predictions = model.predict(X_test)
    
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)
    
    print(f"Model Performance -> RMSE: {rmse:.2f} kWh | R2 Score: {r2:.4f}")
    
    # Save Model
    os.makedirs("models", exist_ok=True)
    joblib.dump(model, "models/rf_energy_model.pkl")
    print("Model saved to models/rf_energy_model.pkl")
    
    # Visualization (Actual vs Predicted for a 1-week slice)
    os.makedirs("outputs", exist_ok=True)
    plt.figure(figsize=(14, 6))
    # Plotting just 168 hours (1 week) to make the graph readable
    plt.plot(df['Timestamp'].iloc[split_index:split_index+168], y_test[:168], label='Actual', marker='.')
    plt.plot(df['Timestamp'].iloc[split_index:split_index+168], predictions[:168], label='Predicted', marker='.', alpha=0.7)
    plt.title('Energy Consumption Forecasting: Actual vs Predicted (1 Week View)')
    plt.xlabel('Date')
    plt.ylabel('Energy (kWh)')
    plt.legend()
    plt.grid(True)
    plt.savefig("outputs/forecast_results.png")
    print("Visualization saved to outputs/forecast_results.png")

if __name__ == "__main__":
    train_model()