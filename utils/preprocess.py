"""
NASA Battery Dataset Preprocessor
"""
import pandas as pd
import numpy as np
import os

# ─── CONFIG ───────────────────────────────────────────
DATA_DIR  = r"C:\Users\saksh\Downloads\archive (6)\cleaned_dataset\data"
META_PATH = r"C:\Users\saksh\Downloads\archive (6)\cleaned_dataset\metadata.csv"
BATTERIES = ["B0005", "B0006", "B0007", "B0018"]
EOL_CAPACITY = 1.4
OUTPUT_PATH = r"D:\ev-battery-monitoring\data\battery_data.csv"
# ──────────────────────────────────────────────────────

def load_metadata():
    meta = pd.read_csv(META_PATH)
    meta.columns = meta.columns.str.strip()
    filtered = meta[
        (meta["battery_id"].isin(BATTERIES)) &
        (meta["type"] == "discharge") &
        (meta["Capacity"].notna())
    ].copy()
    filtered = filtered.sort_values(["battery_id", "test_id"]).reset_index(drop=True)
    filtered["Capacity"] = pd.to_numeric(filtered["Capacity"], errors="coerce")
    print(f"✅ Found {len(filtered)} discharge experiments")
    return filtered

def compute_soh_rul(meta_df):
    records = []
    for battery in BATTERIES:
        bdf = meta_df[meta_df["battery_id"] == battery].copy().reset_index(drop=True)
        if len(bdf) == 0:
            print(f"⚠️  No data for {battery}")
            continue
        initial_capacity = bdf["Capacity"].iloc[0]
        eol_idx = bdf[bdf["Capacity"] < EOL_CAPACITY].index
        eol_cycle = eol_idx[0] if len(eol_idx) > 0 else len(bdf)
        for i, row in bdf.iterrows():
            soh = round((row["Capacity"] / initial_capacity) * 100, 2)
            rul = max(0, eol_cycle - i)
            records.append({
                "battery_id":   battery,
                "cycle":        i + 1,
                "filename":     row["filename"],
                "capacity":     round(row["Capacity"], 6),
                "SOH":          soh,
                "RUL":          rul,
                "ambient_temp": row["ambient_temperature"]
            })
    return pd.DataFrame(records)

def extract_sensor_features(filename):
    filepath = os.path.join(DATA_DIR, filename)
    try:
        df = pd.read_csv(filepath)
        df.columns = df.columns.str.strip()
        voltage_col = next((c for c in df.columns if "Voltage" in c), None)
        current_col = next((c for c in df.columns if "Current" in c), None)
        temp_col    = next((c for c in df.columns if "Temperature" in c), None)
        return {
            "voltage_mean":     round(df[voltage_col].mean(), 4) if voltage_col else None,
            "voltage_min":      round(df[voltage_col].min(), 4)  if voltage_col else None,
            "current_mean":     round(df[current_col].mean(), 4) if current_col else None,
            "temperature_mean": round(df[temp_col].mean(), 4)    if temp_col    else None,
            "temperature_max":  round(df[temp_col].max(), 4)     if temp_col    else None,
        }
    except Exception as e:
        print(f"⚠️  Could not read {filename}: {e}")
        return {"voltage_mean": None, "voltage_min": None,
                "current_mean": None, "temperature_mean": None, "temperature_max": None}

def preprocess_and_save():
    print("=" * 50)
    print("  NASA Battery Preprocessor")
    print("=" * 50)
    meta_df     = load_metadata()
    meta_soh_df = compute_soh_rul(meta_df)
    print("\n📂 Reading discharge files...")
    all_features = []
    for _, row in meta_soh_df.iterrows():
        features = extract_sensor_features(row["filename"])
        features.update({
            "battery_id":   row["battery_id"],
            "cycle":        row["cycle"],
            "capacity":     row["capacity"],
            "ambient_temp": row["ambient_temp"],
            "SOH":          row["SOH"],
            "RUL":          row["RUL"],
        })
        all_features.append(features)
    df = pd.DataFrame(all_features).dropna().reset_index(drop=True)
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"✅ Saved {len(df)} rows to {OUTPUT_PATH}")
    print(df[["battery_id","cycle","voltage_mean","temperature_mean","SOH","RUL"]].head(8).to_string(index=False))
    return df

if __name__ == "__main__":
    preprocess_and_save()