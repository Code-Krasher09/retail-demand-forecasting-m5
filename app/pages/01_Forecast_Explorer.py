import streamlit as st

from utils import load_business_summary

st.set_page_config(page_title="Forecast Explorer", page_icon="🔍")
st.title("🔍 Forecast Explorer")

df = load_business_summary()

if df.empty:
    st.warning("No data found. Please run the analytics pipeline first.")
else:
    st.sidebar.header("Filters")

    cat_filter = st.sidebar.multiselect("Category", options=df["cat_id"].unique())
    if cat_filter:
        df = df[df["cat_id"].isin(cat_filter)]

    dept_filter = st.sidebar.multiselect("Department", options=df["dept_id"].unique())
    if dept_filter:
        df = df[df["dept_id"].isin(dept_filter)]

    item_filter = st.sidebar.selectbox("Select SKU", options=df["id"].unique())

    if item_filter:
        item_data = df[df["id"] == item_filter].iloc[0]

        st.subheader(f"SKU: {item_data['item_id']}")

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Average Daily Demand", f"{item_data['mean_demand']:.2f}")
        col2.metric("Revenue Contribution", f"${item_data['revenue']:,.2f}")
        col3.metric("Safety Stock", f"{item_data['safety_stock_ml']}")
        col4.metric("Reorder Point", f"{item_data['reorder_point']}")

        st.markdown("### Forecast Distribution Profile")

        import numpy as np
        import plotly.graph_objects as go
        from scipy.stats import norm

        mean = item_data["mean_demand"]
        std = item_data["std_demand"]

        if std == 0:
            st.info("Insufficient variance to plot demand distribution.")
        else:
            x = np.linspace(max(0, mean - 4 * std), mean + 4 * std, 100)
            y = norm.pdf(x, mean, std)

            fig = go.Figure()
            fig.add_trace(go.Scatter(x=x, y=y, mode="lines", name="Demand Density"))
            fig.add_vline(
                x=mean,
                line_dash="dash",
                line_color="blue",
                annotation_text="Mean Demand",
            )
            fig.add_vline(
                x=item_data["reorder_point"],
                line_dash="dash",
                line_color="red",
                annotation_text="Reorder Point",
            )

            fig.update_layout(
                title="Demand Volatility & Inventory Targets",
                xaxis_title="Daily Units",
                yaxis_title="Probability Density",
            )
            st.plotly_chart(fig, use_container_width=True)
