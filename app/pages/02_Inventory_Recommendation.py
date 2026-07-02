import streamlit as st

from utils import load_business_summary

st.set_page_config(page_title="Inventory Recommendation", page_icon="📦")
st.title("📦 Inventory Recommendation & Prescriptions")

df = load_business_summary()

if df.empty:
    st.warning("No data found.")
else:
    st.sidebar.header("Filters")
    abc_filter = st.sidebar.multiselect(
        "ABC Class", options=["A", "B", "C"], default=["A", "B", "C"]
    )
    xyz_filter = st.sidebar.multiselect(
        "XYZ Class", options=["X", "Y", "Z"], default=["X", "Y", "Z"]
    )
    high_risk_only = st.sidebar.checkbox("Show High-Risk SKUs Only")

    filtered_df = df[df["ABC"].isin(abc_filter) & df["XYZ"].isin(xyz_filter)]
    if high_risk_only:
        filtered_df = filtered_df[filtered_df["is_high_risk"] == True]

    st.markdown(f"Found **{len(filtered_df)}** SKUs matching criteria.")

    display_cols = [
        "id",
        "item_id",
        "cat_id",
        "ABC",
        "XYZ",
        "velocity",
        "safety_stock_ml",
        "reorder_point",
        "recommendation",
    ]
    st.dataframe(filtered_df[display_cols], height=600)

    csv = filtered_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Data as CSV",
        data=csv,
        file_name="inventory_recommendations.csv",
        mime="text/csv",
    )
