
import streamlit as st
import pandas as pd
import plotly.express as px
import numpy as np

# Page configuration
st.set_page_config(
    page_title="Walmart Sales Forecasting",
    page_icon="📊",
    layout="wide"
)

# Load data
@st.cache_data
def load_data():
    df = pd.read_csv("outputs/all_predictions.csv")
    df["Date"] = pd.to_datetime(df["Date"])
    return df

df = load_data()

# Title
st.title("📊 Walmart Sales Forecasting Dashboard")
st.caption("Weekly Demand Forecasting & Inventory Planning")

# Sidebar filters
st.sidebar.header("Dashboard Filters")

stores = sorted(df["Store"].unique())
selected_store = st.sidebar.selectbox("Select Store", stores)

models = sorted(df["model"].unique())
selected_model = st.sidebar.selectbox("Select Model", models)

# Filter data
filtered = df[
    (df["Store"] == selected_store) &
    (df["model"] == selected_model)
].sort_values("Date")

# KPI calculations
total_sales = filtered["actual"].sum()

wape = (
    filtered["abs_err"].sum() / total_sales * 100
    if total_sales else 0
)

mae = filtered["abs_err"].mean()

rmse = np.sqrt((filtered["err"] ** 2).mean())

# KPI cards
c1, c2, c3, c4 = st.columns(4)

c1.metric("Store", selected_store)
c2.metric("Total Actual Sales", f"${total_sales:,.0f}")
c3.metric("Forecast WAPE", f"{wape:.2f}%")
c4.metric("MAE", f"${mae:,.0f}")

st.divider()

# Actual vs predicted sales
st.subheader("Actual vs Predicted Weekly Sales")

fig = px.line(
    filtered,
    x="Date",
    y=["actual", "pred"],
    markers=True,
    labels={
        "value": "Weekly Sales ($)",
        "variable": "Sales Type",
        "Date": "Week"
    },
    title=f"Store {selected_store} - {selected_model}"
)

st.plotly_chart(fig, use_container_width=True)

# Model comparison
st.subheader("Forecasting Model Comparison")

comparison = (
    df.groupby("model")
    .apply(
        lambda x: pd.Series({
            "WAPE (%)": x["abs_err"].sum() /
            x["actual"].sum() * 100,
            "MAE": x["abs_err"].mean(),
            "RMSE": np.sqrt((x["err"] ** 2).mean())
        }),
        include_groups=False
    )
    .reset_index()
    .sort_values("WAPE (%)")
)

fig2 = px.bar(
    comparison,
    x="model",
    y="WAPE (%)",
    color="model",
    title="Forecast Accuracy Comparison (Lower is Better)"
)

st.plotly_chart(fig2, use_container_width=True)

st.dataframe(comparison, use_container_width=True)

# Event analysis
st.subheader("Sales Forecasting Error by Event")

event_data = (
    df.groupby("event")["abs_err"]
    .mean()
    .reset_index()
)

fig3 = px.bar(
    event_data,
    x="event",
    y="abs_err",
    color="event",
    title="Average Forecasting Error by Event"
)

st.plotly_chart(fig3, use_container_width=True)

# Forecast records
st.subheader("Forecast Data")

st.dataframe(filtered, use_container_width=True)

# Download
st.download_button(
    label="Download Forecast CSV",
    data=filtered.to_csv(index=False),
    file_name="walmart_forecast.csv",
    mime="text/csv"
)

st.success("Dashboard loaded successfully!")
