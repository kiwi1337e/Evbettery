"""import streamlit as st
import pandas as pd
import pickle
import time
import matplotlib.pyplot as plt

DATA_PATH  = r"D:\ev-battery-monitoring\data\battery_data.csv"
MODEL_PATH = r"D:\ev-battery-monitoring\model\model.pkl"
FEATURES   = ["cycle", "voltage_mean", "voltage_min", "current_mean",
               "temperature_mean", "temperature_max", "ambient_temp"]

# ── Page config ───────────────────────────────────────
st.set_page_config(page_title="EV Battery Monitor", page_icon="🔋", layout="wide")
st.title("🔋 AI-Based EV Battery Monitoring System")
st.caption("Real-time SOH & RUL prediction using NASA Battery Dataset + Random Forest")

# ── Load model ────────────────────────────────────────
@st.cache_resource
def load_model():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

model_data = load_model()
df         = load_data()

# ── Sidebar controls ──────────────────────────────────
st.sidebar.header("⚙️ Controls")
battery    = st.sidebar.selectbox("Select Battery", df["battery_id"].unique())
max_cycles = len(df[df["battery_id"] == battery])
cycle_idx  = st.sidebar.slider("Cycle", 1, max_cycles, 1)

# ── Get selected row ──────────────────────────────────
row = df[(df["battery_id"] == battery)].iloc[cycle_idx - 1]

# ── Predict ───────────────────────────────────────────
input_df = pd.DataFrame([row[FEATURES]])
soh = round(float(model_data["soh_model"].predict(input_df)[0]), 2)
rul = round(float(model_data["rul_model"].predict(input_df)[0]), 2)

# ── Top metrics ───────────────────────────────────────
st.subheader(f"📊 Battery {battery} — Cycle {cycle_idx}")
col1, col2, col3, col4 = st.columns(4)
col1.metric("🔋 SOH",         f"{soh}%")
col2.metric("⏳ RUL",         f"{int(rul)} cycles")
col3.metric("⚡ Voltage",     f"{row['voltage_mean']} V")
col4.metric("🌡️ Temperature", f"{row['temperature_mean']} °C")

# ── SOH status bar ────────────────────────────────────
st.subheader("🩺 Battery Health Status")
if soh >= 90:
    st.success(f"✅ EXCELLENT — SOH {soh}%")
elif soh >= 80:
    st.info(f"🟡 GOOD — SOH {soh}%")
elif soh >= 70:
    st.warning(f"⚠️ DEGRADING — SOH {soh}%")
else:
    st.error(f"❌ CRITICAL — SOH {soh}%")

st.progress(int(soh))

# ── Charts ────────────────────────────────────────────
battery_df = df[df["battery_id"] == battery].copy()
battery_df["predicted_SOH"] = model_data["soh_model"].predict(battery_df[FEATURES])
battery_df["predicted_RUL"] = model_data["rul_model"].predict(battery_df[FEATURES])

col5, col6 = st.columns(2)

with col5:
    st.subheader("📉 SOH Over Cycles")
    fig, ax = plt.subplots()
    ax.plot(battery_df["cycle"], battery_df["SOH"],           label="Actual SOH",    color="blue",   alpha=0.5)
    ax.plot(battery_df["cycle"], battery_df["predicted_SOH"], label="Predicted SOH", color="orange", linestyle="--")
    ax.axvline(x=cycle_idx, color="red", linestyle=":", label="Current Cycle")
    ax.set_xlabel("Cycle")
    ax.set_ylabel("SOH (%)")
    ax.legend()
    st.pyplot(fig)

with col6:
    st.subheader("📉 RUL Over Cycles")
    fig2, ax2 = plt.subplots()
    ax2.plot(battery_df["cycle"], battery_df["RUL"],           label="Actual RUL",    color="green",  alpha=0.5)
    ax2.plot(battery_df["cycle"], battery_df["predicted_RUL"], label="Predicted RUL", color="red",    linestyle="--")
    ax2.axvline(x=cycle_idx, color="blue", linestyle=":", label="Current Cycle")
    ax2.set_xlabel("Cycle")
    ax2.set_ylabel("RUL (cycles)")
    ax2.legend()
    st.pyplot(fig2)

# ── Raw sensor data ───────────────────────────────────
st.subheader("📡 Raw Sensor Data")
st.dataframe(battery_df[["cycle","voltage_mean","current_mean","temperature_mean","SOH","RUL"]].style.highlight_max(axis=0), use_container_width=True)

import streamlit as st
import pandas as pd
import pickle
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

st.title("🔋 AI-Based EV Battery Monitoring System")
st.caption("Real-time SOH & RUL prediction using NASA Battery Dataset + Random Forest")

st.sidebar.header("⚙️ Controls")
battery    = st.sidebar.selectbox("Select Battery", df["battery_id"].unique())
max_cycles = len(df[df["battery_id"] == battery])
cycle_idx  = st.sidebar.slider("Cycle", 1, max_cycles, 1)

row      = df[(df["battery_id"] == battery)].iloc[cycle_idx - 1]
input_df = pd.DataFrame([row[FEATURES]])
soh      = round(float(model_data["soh_model"].predict(input_df)[0]), 2)
rul      = round(float(model_data["rul_model"].predict(input_df)[0]), 2)

st.subheader(f"📊 Battery {battery} — Cycle {cycle_idx}")
col1, col2, col3, col4 = st.columns(4)
col1.metric("🔋 SOH",         f"{soh}%")
col2.metric("⏳ RUL",         f"{int(rul)} cycles")
col3.metric("⚡ Voltage",     f"{row['voltage_mean']} V")
col4.metric("🌡️ Temperature", f"{row['temperature_mean']} °C")

st.subheader("🩺 Battery Health Status")
if soh >= 90:
    st.success(f"✅ EXCELLENT — SOH {soh}%")
elif soh >= 80:
    st.info(f"🟡 GOOD — SOH {soh}%")
elif soh >= 70:
    st.warning(f"⚠️ DEGRADING — SOH {soh}%")
else:
    st.error(f"❌ CRITICAL — SOH {soh}%")
st.progress(int(soh))

battery_df = df[df["battery_id"] == battery].copy()
battery_df["predicted_SOH"] = model_data["soh_model"].predict(battery_df[FEATURES])
battery_df["predicted_RUL"] = model_data["rul_model"].predict(battery_df[FEATURES])

col5, col6 = st.columns(2)
with col5:
    st.subheader("📉 SOH Over Cycles")
    fig, ax = plt.subplots()
    ax.plot(battery_df["cycle"], battery_df["SOH"],           label="Actual SOH",    color="blue",   alpha=0.5)
    ax.plot(battery_df["cycle"], battery_df["predicted_SOH"], label="Predicted SOH", color="orange", linestyle="--")
    ax.axvline(x=cycle_idx, color="red", linestyle=":", label="Current Cycle")
    ax.set_xlabel("Cycle")
    ax.set_ylabel("SOH (%)")
    ax.legend()
    st.pyplot(fig)

with col6:
    st.subheader("📉 RUL Over Cycles")
    fig2, ax2 = plt.subplots()
    ax2.plot(battery_df["cycle"], battery_df["RUL"],           label="Actual RUL",    color="green",  alpha=0.5)
    ax2.plot(battery_df["cycle"], battery_df["predicted_RUL"], label="Predicted RUL", color="red",    linestyle="--")
    ax2.axvline(x=cycle_idx, color="blue", linestyle=":", label="Current Cycle")
    ax2.set_xlabel("Cycle")
    ax2.set_ylabel("RUL (cycles)")
    ax2.legend()
    st.pyplot(fig2)

st.subheader("📡 Raw Sensor Data")
st.dataframe(battery_df[["cycle","voltage_mean","current_mean","temperature_mean","SOH","RUL"]], use_container_width=True)"""
import streamlit as st
import pandas as pd
import pickle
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

st.title("🔋 AI-Based EV Battery Monitoring System")
st.caption("Real-time SOH & RUL prediction using NASA Battery Dataset + Random Forest")

st.sidebar.header("⚙️ Controls")
battery    = st.sidebar.selectbox("Battery", df["battery_id"].unique(), key="app_battery")
max_cycles = len(df[df["battery_id"] == battery])
cycle_idx  = st.sidebar.slider("Cycle", 1, max_cycles, 1, key="app_cycle")

row      = df[(df["battery_id"] == battery)].iloc[cycle_idx - 1]
input_df = pd.DataFrame([row[FEATURES]])
soh      = round(float(model_data["soh_model"].predict(input_df)[0]), 2)
rul      = round(float(model_data["rul_model"].predict(input_df)[0]), 2)

st.subheader(f"📊 Battery {battery} — Cycle {cycle_idx}")
col1, col2, col3, col4 = st.columns(4)
col1.metric("🔋 SOH",         f"{soh}%")
col2.metric("⏳ RUL",         f"{int(rul)} cycles")
col3.metric("⚡ Voltage",     f"{row['voltage_mean']} V")
col4.metric("🌡️ Temperature", f"{row['temperature_mean']} °C")

st.subheader("🩺 Battery Health Status")
if soh >= 90:
    st.success(f"✅ EXCELLENT — SOH {soh}%")
elif soh >= 80:
    st.info(f"🟡 GOOD — SOH {soh}%")
elif soh >= 70:
    st.warning(f"⚠️ DEGRADING — SOH {soh}%")
else:
    st.error(f"❌ CRITICAL — SOH {soh}%")
st.progress(int(soh))

battery_df = df[df["battery_id"] == battery].copy()
battery_df["predicted_SOH"] = model_data["soh_model"].predict(battery_df[FEATURES])
battery_df["predicted_RUL"] = model_data["rul_model"].predict(battery_df[FEATURES])

col5, col6 = st.columns(2)
with col5:
    st.subheader("📉 SOH Over Cycles")
    fig, ax = plt.subplots()
    ax.plot(battery_df["cycle"], battery_df["SOH"],           label="Actual SOH",    color="blue",   alpha=0.5)
    ax.plot(battery_df["cycle"], battery_df["predicted_SOH"], label="Predicted SOH", color="orange", linestyle="--")
    ax.axvline(x=cycle_idx, color="red", linestyle=":", label="Current Cycle")
    ax.set_xlabel("Cycle"); ax.set_ylabel("SOH (%)"); ax.legend()
    st.pyplot(fig)

with col6:
    st.subheader("📉 RUL Over Cycles")
    fig2, ax2 = plt.subplots()
    ax2.plot(battery_df["cycle"], battery_df["RUL"],           label="Actual RUL",   color="green", alpha=0.5)
    ax2.plot(battery_df["cycle"], battery_df["predicted_RUL"], label="Predicted RUL",color="red",   linestyle="--")
    ax2.axvline(x=cycle_idx, color="blue", linestyle=":", label="Current Cycle")
    ax2.set_xlabel("Cycle"); ax2.set_ylabel("RUL (cycles)"); ax2.legend()
    st.pyplot(fig2)

st.subheader("📡 Raw Sensor Data")
st.dataframe(battery_df[["cycle","voltage_mean","current_mean","temperature_mean","SOH","RUL"]], use_container_width=True)