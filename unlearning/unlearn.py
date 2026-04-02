"""
Machine Unlearning Module
Removes noisy/faulty data and retrains the model.
"""
import pandas as pd
import pickle
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

DATA_PATH  = r"D:\ev-battery-monitoring\data\battery_data.csv"
MODEL_PATH = r"D:\ev-battery-monitoring\model\model.pkl"

FEATURES = ["cycle", "voltage_mean", "voltage_min", "current_mean",
            "temperature_mean", "temperature_max", "ambient_temp"]

def remove_noisy_data(df):
    """Remove outliers and faulty readings."""
    before = len(df)

    # Remove physically impossible readings
    df = df[df["voltage_mean"]     > 2.5]   # voltage too low = faulty
    df = df[df["voltage_mean"]     < 4.5]   # voltage too high = faulty
    df = df[df["temperature_mean"] < 60]    # temp too high = faulty
    df = df[df["temperature_mean"] > 0]     # temp too low = faulty
    df = df[df["SOH"]              > 0]     # negative SOH = faulty
    df = df[df["SOH"]              <= 100]  # SOH > 100 = faulty

    after = len(df)
    print(f"🧹 Removed {before - after} noisy rows. Remaining: {after}")
    return df

def retrain(df):
    """Retrain model on cleaned data."""
    X      = df[FEATURES]
    y_soh  = df["SOH"]
    y_rul  = df["RUL"]

    X_train, X_test, ysoh_train, ysoh_test, yrul_train, yrul_test = train_test_split(
        X, y_soh, y_rul, test_size=0.2, random_state=42
    )

    soh_model = RandomForestRegressor(n_estimators=100, random_state=42)
    soh_model.fit(X_train, ysoh_train)

    rul_model = RandomForestRegressor(n_estimators=100, random_state=42)
    rul_model.fit(X_train, yrul_train)

    print(f"✅ Retrained SOH R²: {r2_score(ysoh_test, soh_model.predict(X_test)):.4f}")
    print(f"✅ Retrained RUL R²: {r2_score(yrul_test, rul_model.predict(X_test)):.4f}")

    with open(MODEL_PATH, "wb") as f:
        pickle.dump({"soh_model": soh_model, "rul_model": rul_model, "features": FEATURES}, f)

    print(f"✅ Updated model saved!")

def unlearn():
    print("=" * 50)
    print("  Machine Unlearning Module")
    print("=" * 50)

    df      = pd.read_csv(DATA_PATH)
    df      = remove_noisy_data(df)
    retrain(df)

if __name__ == "__main__":
    unlearn()