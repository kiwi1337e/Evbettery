"""
Edge Computing Processor - Page 5
Demonstrates local/edge processing with latency and resource monitoring.
"""

import streamlit as st
import pandas as pd
import pickle
import time
import platform
import psutil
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

st.title("⚡ Edge Computing Processor")
st.caption("All processing happens locally on this device — no cloud, no internet required")

# ── Device Info ───────────────────────────────────────
st.subheader("🖥️ Edge Device Information")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Device",    platform.node())
c2.metric("OS",        platform.system())
c3.metric("Processor", platform.processor()[:20] + "...")
c4.metric("Python",    platform.python_version())

# ── Live Resource Monitor ─────────────────────────────
st.markdown("---")
st.subheader("📊 Live Resource Monitor")

cpu    = psutil.cpu_percent(interval=1)
ram    = psutil.virtual_memory()
disk   = psutil.disk_usage("C:\\")

r1, r2, r3 = st.columns(3)
r1.metric("🔧 CPU Usage",       f"{cpu}%")
r2.metric("🧠 RAM Used",        f"{ram.percent}%",  delta=f"{round(ram.used/1e9, 1)} GB used")
r3.metric("💾 Disk Free",       f"{round(disk.free/1e9, 1)} GB")

# ── Edge Processing Demo ──────────────────────────────
st.markdown("---")
st.subheader("⚡ Edge Processing — Live Latency Test")
st.write("Click the button to simulate edge processing and measure response time:")

battery  = st.selectbox("Select Battery", df["battery_id"].unique())
battery_df = df[df["battery_id"] == battery].reset_index(drop=True)

if st.button("▶️ Run Edge Processing"):
    latencies = []
    soh_vals  = []
    rul_vals  = []
    cycles    = []

    progress = st.progress(0)
    status   = st.empty()

    # Process 20 cycles and measure latency each time
    sample_df = battery_df.head(20)

    for i, (_, row) in enumerate(sample_df.iterrows()):
        start    = time.perf_counter()
        input_df = pd.DataFrame([row[FEATURES]])
        soh      = float(model_data["soh_model"].predict(input_df)[0])
        rul      = float(model_data["rul_model"].predict(input_df)[0])
        end      = time.perf_counter()

        latency = round((end - start) * 1000, 3)  # ms
        latencies.append(latency)
        soh_vals.append(round(soh, 2))
        rul_vals.append(round(rul, 2))
        cycles.append(int(row["cycle"]))

        progress.progress((i + 1) / 20)
        status.text(f"Processing cycle {int(row['cycle'])}... latency: {latency} ms")
        time.sleep(0.05)

    st.success("✅ Edge processing complete!")

    # ── Latency stats ──────────────────────────────────
    st.markdown("---")
    st.subheader("📈 Latency Results")
    l1, l2, l3 = st.columns(3)
    l1.metric("⚡ Avg Latency",  f"{round(sum(latencies)/len(latencies), 3)} ms")
    l2.metric("🔺 Max Latency",  f"{max(latencies)} ms")
    l3.metric("🔻 Min Latency",  f"{min(latencies)} ms")

    # ── Latency chart ──────────────────────────────────
    fig, ax = plt.subplots(figsize=(12, 3))
    ax.plot(cycles, latencies, color="blue", marker="o", linewidth=2)
    ax.fill_between(cycles, latencies, alpha=0.2, color="blue")
    ax.set_xlabel("Cycle")
    ax.set_ylabel("Latency (ms)")
    ax.set_title("Edge Processing Latency Per Cycle")
    ax.axhline(y=sum(latencies)/len(latencies), color="red",
               linestyle="--", label=f"Avg: {round(sum(latencies)/len(latencies),3)} ms")
    ax.legend()
    st.pyplot(fig)

    # ── Predictions table ──────────────────────────────
    st.subheader("📋 Edge Prediction Results")
    results_df = pd.DataFrame({
        "Cycle":   cycles,
        "SOH (%)": soh_vals,
        "RUL":     rul_vals,
        "Latency (ms)": latencies
    })
    st.dataframe(results_df, use_container_width=True)