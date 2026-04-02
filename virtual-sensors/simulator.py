"""
Virtual Sensor Simulator
Reads battery_data.csv row-by-row to simulate real-time sensor stream.
"""
import pandas as pd
import time

DATA_PATH = r"D:\ev-battery-monitoring\data\battery_data.csv"

def load_dataset():
    return pd.read_csv(DATA_PATH)

def generate_sensor_data(row):
    return {
        "battery_id":  row["battery_id"],
        "cycle":       int(row["cycle"]),
        "voltage":     round(float(row["voltage_mean"]), 4),
        "current":     round(float(row["current_mean"]), 4),
        "temperature": round(float(row["temperature_mean"]), 4),
    }

def stream_sensor_data(delay=0.1):
    """Yields one sensor reading at a time — simulates real-time hardware."""
    df = load_dataset()
    for _, row in df.iterrows():
        yield generate_sensor_data(row)
        time.sleep(delay)

if __name__ == "__main__":
    print("🔌 Virtual Sensor Stream Started...\n")
    for i, reading in enumerate(stream_sensor_data(delay=0.05)):
        print(f"Reading {i+1}: {reading}")
        if i >= 9:
            print("... stream continues")
            break