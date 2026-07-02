import plotly.express as px
import streamlit as st

from utils import load_business_summary

st.set_page_config(page_title="Business KPIs", page_icon="📊")
st.title("📊 Business KPIs (Store CA_1)")

df = load_business_summary()

if df.empty:
    st.warning("No data found.")
else:
    total_savings = df["inventory_savings"].sum()
    high_risk = df["is_high_risk"].sum()
    total_revenue = df["revenue"].sum()

    col1, col2, col3 = st.columns(3)
    col1.metric("Projected Annual Savings", f"${total_savings:,.2f}")
    col2.metric("High-Risk SKUs", f"{high_risk:,}")
    col3.metric("Total Projected Revenue", f"${total_revenue:,.2f}")

    st.markdown("---")

    row1_col1, row1_col2 = st.columns(2)

    with row1_col1:
        st.subheader("Revenue by ABC Class")
        abc_rev = df.groupby("ABC")["revenue"].sum().reset_index()
        fig_abc = px.pie(
            abc_rev,
            values="revenue",
            names="ABC",
            hole=0.4,
            color="ABC",
            color_discrete_map={"A": "#1f77b4", "B": "#ff7f0e", "C": "#2ca02c"},
        )
        st.plotly_chart(fig_abc, use_container_width=True)

    with row1_col2:
        st.subheader("SKU Count by XYZ Class (Volatility)")
        xyz_cnt = df["XYZ"].value_counts().reset_index()
        xyz_cnt.columns = ["XYZ", "Count"]
        fig_xyz = px.bar(
            xyz_cnt,
            x="XYZ",
            y="Count",
            color="XYZ",
            color_discrete_map={"X": "#2ca02c", "Y": "#ff7f0e", "Z": "#d62728"},
        )
        st.plotly_chart(fig_xyz, use_container_width=True)
