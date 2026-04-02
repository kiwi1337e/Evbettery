"""
ML Model Training
Trains Random Forest to predict SOH and RUL from sensor data.
"""
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import pickle
import os

DATA_PATH  = r"D:\ev-battery-monitoring\data\battery_data.csv"
MODEL_PATH = r"D:\ev-battery-monitoring\model\model.pkl"

FEATURES = ["cycle", "voltage_mean", "voltage_min", "current_mean", "temperature_mean", "temperature_max", "ambient_temp"]

def train():
    print("=" * 50)
    print("  Training ML Model")
    print("=" * 50)

    df = pd.read_csv(DATA_PATH)

    X = df[FEATURES]
    y_soh = df["SOH"]
    y_rul = df["RUL"]

    # Split data
    X_train, X_test, ysoh_train, ysoh_test, yrul_train, yrul_test = train_test_split(
        X, y_soh, y_rul, test_size=0.2, random_state=42
    )

    # Train SOH model
    print("\n🔧 Training SOH model...")
    soh_model = RandomForestRegressor(n_estimators=100, random_state=42)
    soh_model.fit(X_train, ysoh_train)
    soh_pred = soh_model.predict(X_test)
    print(f"  SOH MAE : {mean_absolute_error(ysoh_test, soh_pred):.4f}")
    print(f"  SOH R²  : {r2_score(ysoh_test, soh_pred):.4f}")

    # Train RUL model
    print("\n🔧 Training RUL model...")
    rul_model = RandomForestRegressor(n_estimators=100, random_state=42)
    rul_model.fit(X_train, yrul_train)
    rul_pred = rul_model.predict(X_test)
    print(f"  RUL MAE : {mean_absolute_error(yrul_test, rul_pred):.4f}")
    print(f"  RUL R²  : {r2_score(yrul_test, rul_pred):.4f}")

    # Save both models together
    with open(MODEL_PATH, "wb") as f:
        pickle.dump({"soh_model": soh_model, "rul_model": rul_model, "features": FEATURES}, f)

    print(f"\n✅ Models saved to {MODEL_PATH}")

if __name__ == "__main__":
    train()