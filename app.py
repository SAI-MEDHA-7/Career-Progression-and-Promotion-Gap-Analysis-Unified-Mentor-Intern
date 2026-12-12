import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

st.set_page_config(
    page_title="Afficionado Coffee Roasters",
    page_icon="☕",
    layout="wide"
)

st.title("☕ Afficionado Coffee Roasters")
st.caption("Sales Performance and Time-of-Day Demand Dashboard")

@st.cache_data
def load_data():
    df = pd.read_excel(
        "Afficionado Coffee Roasters.xlsx",
        sheet_name="Transactions"
    )

    df.columns = (
        df.columns.str.strip()
        .str.lower()
        .str.replace(" ", "_", regex=False)
    )

    df = df.drop_duplicates().copy()

    df["transaction_qty"] = pd.to_numeric(
        df["transaction_qty"], errors="coerce"
    )
    df["unit_price"] = pd.to_numeric(
        df["unit_price"], errors="coerce"
    )

    def parse_time(value):
        if pd.isna(value):
            return None

        if hasattr(value, "hour") and hasattr(value, "minute"):
            return value

        parsed = pd.to_datetime(str(value), errors="coerce")
        if pd.isna(parsed):
            return None
        return parsed.time()

    df["transaction_time"] = df["transaction_time"].apply(parse_time)

    df["hour"] = df["transaction_time"].apply(
        lambda t: t.hour if t is not None else np.nan
    )

    df = df.dropna(
        subset=[
            "transaction_time",
            "transaction_qty",
            "unit_price",
            "store_location"
        ]
    )

    df = df[
        (df["transaction_qty"] > 0) &
        (df["unit_price"] > 0)
    ].copy()

    df["revenue"] = df["transaction_qty"] * df["unit_price"]

    def classify_time(hour):
        if 6 <= hour <= 11:
            return "Morning"
        elif 12 <= hour <= 16:
            return "Afternoon"
        elif 17 <= hour <= 21:
            return "Evening"
        else:
            return "Late Hours"

    df["time_period"] = df["hour"].apply(classify_time)

    return df


try:
    df = load_data()
except Exception as error:
    st.error(f"Unable to load the Excel file: {error}")
    st.info(
        "Place Afficionado Coffee Roasters.xlsx "
        "in the same folder as app.py."
    )
    st.stop()

# Sidebar filters
st.sidebar.header("Dashboard Filters")

stores = sorted(df["store_location"].dropna().unique().tolist())

selected_stores = st.sidebar.multiselect(
    "Store location",
    options=stores,
    default=stores
)

hour_min, hour_max = st.sidebar.slider(
    "Hour range",
    min_value=0,
    max_value=23,
    value=(0, 23)
)

metric_choice = st.sidebar.radio(
    "Choose metric",
    ["Revenue", "Quantity"]
)

filtered = df[
    df["store_location"].isin(selected_stores) &
    df["hour"].between(hour_min, hour_max)
].copy()

if filtered.empty:
    st.warning("No records match the selected filters.")
    st.stop()

metric_column = (
    "revenue" if metric_choice == "Revenue"
    else "transaction_qty"
)

metric_label = (
    "Revenue ($)" if metric_choice == "Revenue"
    else "Quantity Sold"
)

# KPI cards
total_revenue = filtered["revenue"].sum()
total_quantity = filtered["transaction_qty"].sum()
record_count = len(filtered)
average_revenue = filtered["revenue"].mean()

c1, c2, c3, c4 = st.columns(4)

c1.metric("Total Revenue", f"${total_revenue:,.2f}")
c2.metric("Units Sold", f"{total_quantity:,.0f}")
c3.metric("Transaction Records", f"{record_count:,}")
c4.metric("Average Revenue per Record", f"${average_revenue:,.2f}")

st.divider()

# Hourly trend
st.subheader(f"Hourly {metric_choice} Trend")

hourly = (
    filtered.groupby("hour")
    .agg(
        revenue=("revenue", "sum"),
        quantity=("transaction_qty", "sum"),
        transaction_records=("transaction_id", "count")
    )
    .reset_index()
)

hourly = hourly.sort_values("hour")

fig_hourly = px.line(
    hourly,
    x="hour",
    y=metric_column,
    markers=True,
    title=f"Hourly {metric_choice}"
)

fig_hourly.update_layout(
    xaxis_title="Hour of Day",
    yaxis_title=metric_label,
    xaxis=dict(tickmode="linear", dtick=1)
)

st.plotly_chart(fig_hourly, use_container_width=True)

# Time-period analysis
st.subheader(f"{metric_choice} by Time Period")

period_order = ["Morning", "Afternoon", "Evening", "Late Hours"]

period_data = (
    filtered.groupby("time_period")
    .agg(
        revenue=("revenue", "sum"),
        quantity=("transaction_qty", "sum")
    )
    .reindex(period_order)
    .reset_index()
)

fig_period = px.bar(
    period_data,
    x="time_period",
    y=metric_column,
    title=f"{metric_choice} by Time Period"
)

st.plotly_chart(fig_period, use_container_width=True)

# Store comparison
st.subheader(f"Store-wise {metric_choice}")

store_data = (
    filtered.groupby("store_location")
    .agg(
        revenue=("revenue", "sum"),
        quantity=("transaction_qty", "sum"),
        transaction_records=("transaction_id", "count")
    )
    .reset_index()
)

fig_store = px.bar(
    store_data,
    x="store_location",
    y=metric_column,
    color="store_location",
    title=f"{metric_choice} by Store"
)

st.plotly_chart(fig_store, use_container_width=True)

# Store-hour heatmap
st.subheader(f"Hourly {metric_choice} Heatmap by Store")

heatmap_data = filtered.pivot_table(
    index="store_location",
    columns="hour",
    values=metric_column,
    aggfunc="sum",
    fill_value=0
)

fig_heatmap = px.imshow(
    heatmap_data,
    aspect="auto",
    color_continuous_scale="YlGnBu",
    labels={
        "x": "Hour of Day",
        "y": "Store Location",
        "color": metric_label
    },
    title=f"Store-wise Hourly {metric_choice}"
)

st.plotly_chart(fig_heatmap, use_container_width=True)

# Product category analysis
st.subheader(f"Product Category {metric_choice}")

category_data = (
    filtered.groupby("product_category")
    .agg(
        revenue=("revenue", "sum"),
        quantity=("transaction_qty", "sum")
    )
    .reset_index()
    .sort_values(metric_column, ascending=False)
)

fig_category = px.bar(
    category_data,
    x=metric_column,
    y="product_category",
    orientation="h",
    title=f"{metric_choice} by Product Category"
)

st.plotly_chart(fig_category, use_container_width=True)

# Top products
st.subheader(f"Top 10 Products by {metric_choice}")

product_data = (
    filtered.groupby("product_detail")
    .agg(
        revenue=("revenue", "sum"),
        quantity=("transaction_qty", "sum")
    )
    .reset_index()
    .nlargest(10, metric_column)
    .sort_values(metric_column)
)

fig_products = px.bar(
    product_data,
    x=metric_column,
    y="product_detail",
    orientation="h",
    title=f"Top 10 Products by {metric_choice}"
)

st.plotly_chart(fig_products, use_container_width=True)

# Peak-hour summary
st.subheader("Peak Demand Summary")

peak_hour = hourly.loc[hourly["revenue"].idxmax()]
peak_volume_hour = hourly.loc[
    hourly["transaction_records"].idxmax()
]

p1, p2 = st.columns(2)

p1.metric(
    "Peak Revenue Hour",
    f"{int(peak_hour['hour']):02d}:00",
    f"${peak_hour['revenue']:,.2f}"
)

p2.metric(
    "Busiest Transaction Hour",
    f"{int(peak_volume_hour['hour']):02d}:00",
    f"{int(peak_volume_hour['transaction_records']):,} records"
)

# Download filtered data
st.subheader("Export Filtered Data")

st.download_button(
    "Download filtered data as CSV",
    data=filtered.to_csv(index=False).encode("utf-8"),
    file_name="afficionado_filtered_sales.csv",
    mime="text/csv"
)

st.caption(
    "Date-based, weekly, monthly, and day-of-week analyses are "
    "excluded because transaction dates are unavailable. "
    "Revenue is calculated from quantity multiplied by unit price "
    "and does not represent profit."
)
