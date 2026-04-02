"""
Prediction Engine
Loads trained model and predicts SOH + RUL from sensor input.
"""
import pickle
import pandas as pd

MODEL_PATH = r"D:\ev-battery-monitoring\model\model.pkl"

def load_model():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)

def predict(sensor_data: dict):
    """
    Input : sensor_data dict from simulator
    Output: {"SOH": float, "RUL": float}
    """
    model_data = load_model()
    soh_model  = model_data["soh_model"]
    rul_model  = model_data["rul_model"]
    features   = model_data["features"]

    df = pd.DataFrame([sensor_data])[features]

    soh = round(float(soh_model.predict(df)[0]), 2)
    rul = round(float(rul_model.predict(df)[0]), 2)

    return {"SOH": soh, "RUL": rul}

if __name__ == "__main__":
    # Test with a sample reading
    test_input = {
        "cycle":            50,
        "voltage_mean":     3.51,
        "voltage_min":      3.20,
        "current_mean":    -1.83,
        "temperature_mean": 33.5,
        "temperature_max":  35.2,
        "ambient_temp":     24.0
    }

    result = predict(test_input)
    print("🔋 Test Prediction:")
    print(f"   SOH : {result['SOH']}%")
    print(f"   RUL : {result['RUL']} cycles")