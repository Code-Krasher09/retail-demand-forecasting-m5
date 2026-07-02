import streamlit as st

from utils import load_metrics

st.set_page_config(page_title="Model Comparison", page_icon="🤖")
st.title("🤖 Model Comparison & Forecast Accuracy")

metrics_md = load_metrics()

if not metrics_md:
    st.warning("No metrics found.")
else:
    st.markdown(
        "This page reads directly from the live `METRICS.md` documentation artifact, ensuring transparency in model evaluation."
    )
    st.markdown("---")
    st.markdown(metrics_md)
