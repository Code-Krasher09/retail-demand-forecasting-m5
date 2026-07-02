import streamlit as st

st.set_page_config(
    page_title="M5 Demand Forecasting",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("M5 Retail Demand Forecasting System")
st.markdown("""
Welcome to the internal dashboard for the M5 Forecasting Engine.

This platform provides end-to-end visibility into demand forecasts, inventory optimization, and business impact. 
Use the navigation sidebar to explore different functional areas:

- **Forecast Explorer**: Interactively visualize historical sales vs. future predictions.
- **Inventory Recommendation**: Prescriptive policies for SKUs based on ABC/XYZ segmentation.
- **Business KPIs**: High-level impact metrics and projected inventory savings.
- **Model Comparison**: Evaluation metrics of the underlying machine learning models.

*Data is currently scoped to the `CA_1` store.*
""")
