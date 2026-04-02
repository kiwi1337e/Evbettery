"""
Digital Twin Module
Live virtual mirror of the EV battery state.
"""

import streamlit as st
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

DATA_PATH  = r"D:\ev-battery-monitoring\data\battery_data.csv"
MODEL_PATH = r"D:\ev-battery-monitoring\model\model.pkl"
FEATURES   = ["cycle", "voltage_mean", "voltage_min", "current_mean",
               "temperature_mean", "temperature_max", "ambient_temp"]

st.set_page_config(page_title="Digital Twin", page_icon="🔬", layout="wide")
st.title("🔬 EV Battery Digital Twin")
st.caption("A virtual real-time mirror of the physical battery state")

# ── Load ──────────────────────────────────────────────
def load_model():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)

def load_data():
    return pd.read_csv(DATA_PATH)

model_data = load_model()
df         = load_data()

# ── Sidebar ───────────────────────────────────────────
st.sidebar.header("⚙️ Twin Controls")
battery    = st.sidebar.selectbox("Select Battery", df["battery_id"].unique())
max_cycles = len(df[df["battery_id"] == battery])
cycle_idx  = st.sidebar.slider("Simulate Cycle", 1, max_cycles, 1)

# ── Get data ──────────────────────────────────────────
battery_df = df[df["battery_id"] == battery].reset_index(drop=True)
row        = battery_df.iloc[cycle_idx - 1]
input_df   = pd.DataFrame([row[FEATURES]])
soh        = round(float(model_data["soh_model"].predict(input_df)[0]), 2)
rul        = round(float(model_data["rul_model"].predict(input_df)[0]), 2)
voltage    = round(float(row["voltage_mean"]), 4)
current    = round(float(row["current_mean"]), 4)
temp       = round(float(row["temperature_mean"]), 4)

# ── Battery Visual ────────────────────────────────────
def draw_battery(soh):
    fig, ax = plt.subplots(figsize=(4, 7))
    ax.set_xlim(0, 4)
    ax.set_ylim(0, 10)
    ax.axis("off")

    # Battery body
    body = mpatches.FancyBboxPatch((0.5, 0.5), 3, 8,
        boxstyle="round,pad=0.1", linewidth=3,
        edgecolor="black", facecolor="whitesmoke")
    ax.add_patch(body)

    # Battery tip
    tip = mpatches.FancyBboxPatch((1.3, 8.5), 1.4, 0.6,
        boxstyle="round,pad=0.05", linewidth=2,
        edgecolor="black", facecolor="gray")
    ax.add_patch(tip)

    # Fill level based on SOH
    fill_height = (soh / 100) * 7.5
    if soh >= 80:
        color = "#2ecc71"   # green
    elif soh >= 60:
        color = "#f39c12"   # orange
    else:
        color = "#e74c3c"   # red

    fill = mpatches.FancyBboxPatch((0.7, 0.7), 2.6, fill_height,
        boxstyle="round,pad=0.05", linewidth=0,
        edgecolor=color, facecolor=color, alpha=0.85)
    ax.add_patch(fill)

    # SOH text
    ax.text(2, 4.5, f"{soh}%", fontsize=28, fontweight="bold",
            ha="center", va="center", color="white",
            bbox=dict(facecolor="black", alpha=0.4, boxstyle="round"))

    ax.set_title("Battery SOH", fontsize=14, fontweight="bold")
    return fig

# ── Gauge chart ───────────────────────────────────────
def draw_gauge(value, min_val, max_val, title, color):
    fig, ax = plt.subplots(figsize=(3.5, 2.5),
                           subplot_kw=dict(polar=True))
    theta   = np.linspace(np.pi, 0, 100)
    ax.plot(theta, [1]*100, color="lightgray", linewidth=8)

    fill_pct   = (value - min_val) / (max_val - min_val)
    fill_theta = np.linspace(np.pi, np.pi - fill_pct * np.pi, 100)
    ax.plot(fill_theta, [1]*100, color=color, linewidth=8)

    ax.set_ylim(0, 1.5)
    ax.set_yticklabels([])
    ax.set_xticklabels([])
    ax.spines.clear()
    ax.set_title(f"{title}\n{value}", fontsize=12, fontweight="bold", pad=10)
    return fig

# ── Layout ────────────────────────────────────────────
st.subheader(f"🔋 {battery} — Cycle {cycle_idx} Digital Twin")

col1, col2 = st.columns([1, 2])

with col1:
    st.pyplot(draw_battery(soh))

with col2:
    st.markdown("### 📡 Live Sensor Gauges")
    g1, g2, g3 = st.columns(3)
    with g1:
        st.pyplot(draw_gauge(voltage, 2.5, 4.2, "⚡ Voltage (V)", "#3498db"))
    with g2:
        st.pyplot(draw_gauge(abs(current), 0, 3, "🔌 Current (A)", "#9b59b6"))
    with g3:
        st.pyplot(draw_gauge(temp, 20, 60, "🌡️ Temp (°C)", "#e74c3c"))

    # Stats
    st.markdown("### 📊 Twin State")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("SOH",         f"{soh}%")
    c2.metric("RUL",         f"{int(rul)} cycles")
    c3.metric("Voltage",     f"{voltage} V")
    c4.metric("Temperature", f"{temp} °C")

# ── Degradation Timeline ──────────────────────────────
st.markdown("---")
st.subheader("📉 Twin Degradation Timeline")

battery_df["predicted_SOH"] = model_data["soh_model"].predict(battery_df[FEATURES])
battery_df["predicted_RUL"] = model_data["rul_model"].predict(battery_df[FEATURES])

fig3, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4))

# SOH timeline
ax1.plot(battery_df["cycle"], battery_df["SOH"], color="blue", alpha=0.4, label="Actual")
ax1.plot(battery_df["cycle"], battery_df["predicted_SOH"], color="orange", linestyle="--", label="Twin")
ax1.axvline(x=cycle_idx, color="red", linestyle=":", linewidth=2, label="Now")
ax1.set_title("SOH Timeline")
ax1.set_xlabel("Cycle")
ax1.set_ylabel("SOH (%)")
ax1.legend()

# RUL timeline
ax2.plot(battery_df["cycle"], battery_df["RUL"], color="green", alpha=0.4, label="Actual")
ax2.plot(battery_df["cycle"], battery_df["predicted_RUL"], color="red", linestyle="--", label="Twin")
ax2.axvline(x=cycle_idx, color="blue", linestyle=":", linewidth=2, label="Now")
ax2.set_title("RUL Timeline")
ax2.set_xlabel("Cycle")
ax2.set_ylabel("RUL (cycles)")
ax2.legend()

# Voltage timeline
ax3.plot(battery_df["cycle"], battery_df["voltage_mean"], color="purple", alpha=0.7, label="Voltage")
ax3.axvline(x=cycle_idx, color="red", linestyle=":", linewidth=2, label="Now")
ax3.set_title("Voltage Degradation")
ax3.set_xlabel("Cycle")
ax3.set_ylabel("Voltage (V)")
ax3.legend()

plt.tight_layout()
st.pyplot(fig3)

# ── Alert system ──────────────────────────────────────
st.markdown("---")
st.subheader("🚨 Digital Twin Alerts")
if soh < 70:
    st.error("🔴 CRITICAL: Battery SOH below 70%! Immediate replacement needed!")
elif soh < 80:
    st.warning("🟡 WARNING: Battery SOH below 80%. Plan for replacement soon.")
elif temp > 45:
    st.warning("🌡️ WARNING: High temperature detected! Check cooling system.")
elif rul < 20:
    st.warning(f"⏳ WARNING: Only {int(rul)} cycles remaining!")
else:
    st.success("✅ Battery operating normally. Digital Twin stable.")