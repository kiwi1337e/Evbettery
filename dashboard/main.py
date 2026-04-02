
"""import streamlit as st

st.set_page_config(page_title="EV Battery Monitor", page_icon="🔋", layout="wide")

main_page    = st.Page("app.py",               title="Dashboard",        icon="📊")
twin_page    = st.Page("digital_twin.py",      title="Digital Twin",     icon="🔬")
future_page  = st.Page("future_predictor.py",  title="Future Predictor", icon="🔮")
anomaly_page = st.Page("anomaly_detection.py", title="Anomaly Detection",icon="⚠️")

pg = st.navigation([main_page, twin_page, future_page, anomaly_page])
pg.run()
"""
import streamlit as st

st.set_page_config(page_title="EV Battery Monitor", page_icon="🔋", layout="wide")

main_page    = st.Page("app.py",               title="Dashboard",         icon="📊")
twin_page    = st.Page("digital_twin.py",      title="Digital Twin",      icon="🔬")
future_page  = st.Page("future_predictor.py",  title="Future Predictor",  icon="🔮")
anomaly_page = st.Page("anomaly_detection.py", title="Anomaly Detection", icon="⚠️")
edge_page    = st.Page("edge_processor.py",    title="Edge Processor",    icon="⚡")

pg = st.navigation([main_page, twin_page, future_page, anomaly_page, edge_page])
pg.run()