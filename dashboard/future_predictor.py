"""
Future Cycle Predictor - Page 3
Predicts SOH and RUL for the next 50 cycles.
"""

import streamlit as st
import pandas as pd
import pickle
import numpy as np
import matplotlib.pyplot as plt

DATA_PATH  = r"D:\ev-battery-monitoring\data\battery_data.csv"
MODEL_PATH = r"D:\ev-battery-monitoring\model\model.pkl"
FEATURES   = ["cycle", "voltage_mean", "voltage_min", "current_mean",
               "temperature_mean", "temperature_max", "ambient_temp"]

def load_model():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)

def load_data():
    return pd.read_csv(DATA_PATH)

model_data = load_model()
df         = load_data()

st.title("🔮 Future Cycle Predictor")
st.caption("Predicts battery SOH & RUL for the next 50 cycles using trained ML model")

st.sidebar.header("⚙️ Controls")
battery    = st.sidebar.selectbox("Select Battery", df["battery_id"].unique())
future_n   = st.sidebar.slider("Cycles to predict ahead", 10, 50, 30)

battery_df = df[df["battery_id"] == battery].reset_index(drop=True)
last_row   = battery_df.iloc[-1]
last_cycle = int(last_row["cycle"])

# ── Generate future cycles ────────────────────────────
future_rows = []
for i in range(1, future_n + 1):
    future_row = {
        "cycle":            last_cycle + i,
        "voltage_mean":     last_row["voltage_mean"]     - (i * 0.001),
        "voltage_min":      last_row["voltage_min"]      - (i * 0.002),
        "current_mean":     last_row["current_mean"]     - (i * 0.0005),
        "temperature_mean": last_row["temperature_mean"] + (i * 0.05),
        "temperature_max":  last_row["temperature_max"]  + (i * 0.05),
        "ambient_temp":     last_row["ambient_temp"],
    }
    future_rows.append(future_row)

future_df                  = pd.DataFrame(future_rows)
future_df["predicted_SOH"] = model_data["soh_model"].predict(future_df[FEATURES])
future_df["predicted_RUL"] = model_data["rul_model"].predict(future_df[FEATURES])

# ── Current stats ─────────────────────────────────────
current_input = pd.DataFrame([last_row[FEATURES]])
current_soh   = round(float(model_data["soh_model"].predict(current_input)[0]), 2)
current_rul   = round(float(model_data["rul_model"].predict(current_input)[0]), 2)

st.subheader(f"📊 {battery} — Starting from Cycle {last_cycle}")
c1, c2, c3 = st.columns(3)
c1.metric("Current SOH",          f"{current_soh}%")
c2.metric("Current RUL",          f"{int(current_rul)} cycles")
c3.metric("Predicting ahead",     f"{future_n} cycles")

# ── Future SOH chart ──────────────────────────────────
st.markdown("---")
st.subheader("📉 Predicted SOH — Next Cycles")

fig, ax = plt.subplots(figsize=(12, 4))
# Historical
ax.plot(battery_df["cycle"], battery_df["SOH"],
        color="blue", alpha=0.4, label="Historical SOH")
# Future prediction
ax.plot(future_df["cycle"], future_df["predicted_SOH"],
        color="orange", linewidth=2.5, linestyle="--", label="Predicted SOH")
# EOL line
ax.axhline(y=80, color="red", linestyle=":", linewidth=1.5, label="Warning threshold (80%)")
ax.axvline(x=last_cycle, color="green", linestyle=":", linewidth=1.5, label="Now")
ax.fill_between(future_df["cycle"], future_df["predicted_SOH"], alpha=0.1, color="orange")
ax.set_xlabel("Cycle")
ax.set_ylabel("SOH (%)")
ax.legend()
ax.set_title("SOH Forecast")
st.pyplot(fig)

# ── Future RUL chart ──────────────────────────────────
st.subheader("📉 Predicted RUL — Next Cycles")
fig2, ax2 = plt.subplots(figsize=(12, 4))
ax2.plot(battery_df["cycle"], battery_df["RUL"],
         color="green", alpha=0.4, label="Historical RUL")
ax2.plot(future_df["cycle"], future_df["predicted_RUL"],
         color="red", linewidth=2.5, linestyle="--", label="Predicted RUL")
ax2.axvline(x=last_cycle, color="blue", linestyle=":", linewidth=1.5, label="Now")
ax2.fill_between(future_df["cycle"], future_df["predicted_RUL"], alpha=0.1, color="red")
ax2.set_xlabel("Cycle")
ax2.set_ylabel("RUL (cycles)")
ax2.legend()
ax2.set_title("RUL Forecast")
st.pyplot(fig2)

# ── Future table ──────────────────────────────────────
st.markdown("---")
st.subheader("📋 Prediction Table")
display_df = future_df[["cycle", "predicted_SOH", "predicted_RUL"]].copy()
display_df.columns = ["Cycle", "Predicted SOH (%)", "Predicted RUL (cycles)"]
display_df = display_df.round(2)
st.dataframe(display_df, use_container_width=True)

# ── Warning ───────────────────────────────────────────
st.markdown("---")
critical = future_df[future_df["predicted_SOH"] < 80]
if len(critical) > 0:
    first_critical = int(critical.iloc[0]["cycle"])
    st.warning(f"⚠️ Battery {battery} predicted to drop below 80% SOH at cycle {first_critical}!")
else:
    st.success(f"✅ Battery {battery} will stay above 80% SOH for the next {future_n} cycles.")