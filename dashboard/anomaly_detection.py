"""
Anomaly Detection - Page 4
Flags abnormal battery behavior using Isolation Forest.
"""

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
import pickle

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

st.title("⚠️ Anomaly Detection")
st.caption("Detects abnormal battery behavior using Isolation Forest algorithm")

st.sidebar.header("⚙️ Controls")
battery       = st.sidebar.selectbox("Select Battery", df["battery_id"].unique())
contamination = st.sidebar.slider("Sensitivity (anomaly %)", 0.01, 0.20, 0.05)

battery_df = df[df["battery_id"] == battery].reset_index(drop=True)

iso = IsolationForest(contamination=contamination, random_state=42)
battery_df["anomaly"]       = iso.fit_predict(battery_df[FEATURES])
battery_df["anomaly_label"] = battery_df["anomaly"].map({1: "Normal", -1: "Anomaly"})

anomalies = battery_df[battery_df["anomaly"] == -1]
normals   = battery_df[battery_df["anomaly"] ==  1]

st.subheader(f"📊 {battery} — Anomaly Report")
c1, c2, c3 = st.columns(3)
c1.metric("Total Cycles",    len(battery_df))
c2.metric("Anomalies Found", len(anomalies), delta=f"{round(len(anomalies)/len(battery_df)*100,1)}%", delta_color="inverse")
c3.metric("Normal Cycles",   len(normals))

if len(anomalies) > 0:
    st.error(f"🔴 {len(anomalies)} anomalies detected in battery {battery}!")
else:
    st.success(f"✅ No anomalies detected in battery {battery}!")

st.markdown("---")
st.subheader("⚡ Voltage — Anomaly Plot")
fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(battery_df["cycle"], battery_df["voltage_mean"], color="blue", alpha=0.4, linewidth=1, label="Voltage")
ax.scatter(normals["cycle"],   normals["voltage_mean"],   color="green", s=20, alpha=0.6, label="Normal")
ax.scatter(anomalies["cycle"], anomalies["voltage_mean"], color="red",   s=60, marker="X", label="Anomaly", zorder=5)
ax.set_xlabel("Cycle")
ax.set_ylabel("Voltage (V)")
ax.legend()
st.pyplot(fig)

st.subheader("🌡️ Temperature — Anomaly Plot")
fig2, ax2 = plt.subplots(figsize=(12, 4))
ax2.plot(battery_df["cycle"], battery_df["temperature_mean"], color="orange", alpha=0.4, linewidth=1, label="Temperature")
ax2.scatter(normals["cycle"],   normals["temperature_mean"],   color="green", s=20, alpha=0.6, label="Normal")
ax2.scatter(anomalies["cycle"], anomalies["temperature_mean"], color="red",   s=60, marker="X", label="Anomaly", zorder=5)
ax2.set_xlabel("Cycle")
ax2.set_ylabel("Temperature (°C)")
ax2.legend()
st.pyplot(fig2)

st.subheader("🔋 SOH — Anomaly Plot")
fig3, ax3 = plt.subplots(figsize=(12, 4))
ax3.plot(battery_df["cycle"], battery_df["SOH"], color="purple", alpha=0.4, linewidth=1, label="SOH")
ax3.scatter(normals["cycle"],   normals["SOH"],   color="green", s=20, alpha=0.6, label="Normal")
ax3.scatter(anomalies["cycle"], anomalies["SOH"], color="red",   s=60, marker="X", label="Anomaly", zorder=5)
ax3.set_xlabel("Cycle")
ax3.set_ylabel("SOH (%)")
ax3.legend()
st.pyplot(fig3)

st.markdown("---")
st.subheader("📋 Anomaly Details")
if len(anomalies) > 0:
    st.dataframe(
        anomalies[["cycle","voltage_mean","current_mean","temperature_mean","SOH","RUL"]].round(4),
        use_container_width=True
    )
else:
    st.info("No anomalies to display.")