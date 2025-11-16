import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings("ignore")

# 🎯 Streamlit Page Config
st.set_page_config(page_title="AI Superstore Dashboard", layout="wide")
st.title("🤖 AI-Powered Superstore Analytics Dashboard")

# 📂 Load Data
@st.cache_data
def load_data():
    df = pd.read_csv("C:/Users/shiva/OneDrive/Desktop/AI_Predictive_Analytics/data/superstore_sales.csv", encoding="latin1")
    df['Order Date'] = pd.to_datetime(df['Order Date'], errors='coerce')
    df['Ship Date'] = pd.to_datetime(df['Ship Date'], errors='coerce')
    df.dropna(subset=['Sales', 'Profit'], inplace=True)
    df.drop_duplicates(inplace=True)
    return df

df = load_data()
st.success("✅ Data Loaded Successfully!")

# 🧭 Sidebar Filters
st.sidebar.header("🧭 Filters")
regions = ['All'] + sorted(df['Region'].dropna().unique().tolist())
region = st.sidebar.selectbox("Select Region", options=regions)

categories = ['All'] + sorted(df['Category of Goods'].dropna().unique().tolist())
category = st.sidebar.selectbox("Select Category", options=categories)

years = ['All'] + sorted(df['Order Date'].dt.year.dropna().unique().tolist())
year = st.sidebar.selectbox("Select Year", options=years)

# Apply filters
filtered = df.copy()
if region != "All":
    filtered = filtered[filtered['Region'] == region]
if category != "All":
    filtered = filtered[filtered['Category of Goods'] == category]
if year != "All":
    filtered = filtered[filtered['Order Date'].dt.year == year]

# 💡 KPIs Section
st.markdown("### 📊 Key Performance Indicators")
col1, col2, col3, col4 = st.columns(4)

total_sales = filtered['Sales'].sum()
total_profit = filtered['Profit'].sum()
avg_discount = filtered['Discount'].mean() * 100
orders = filtered['Order ID'].nunique()

col1.metric("💰 Total Sales", f"₹{total_sales:,.0f}")
col2.metric("📈 Total Profit", f"₹{total_profit:,.0f}")
col3.metric("🎟 Avg Discount", f"{avg_discount:.2f}%")
col4.metric("📦 Total Orders", orders)

# 💹 Trend Charts
st.markdown("### 📈 Sales & Profit Over Time")
time_df = filtered.groupby(filtered['Order Date'].dt.to_period('M'))[['Sales', 'Profit']].sum().reset_index()
time_df['Order Date'] = time_df['Order Date'].dt.to_timestamp()

fig = go.Figure()
fig.add_trace(go.Scatter(x=time_df['Order Date'], y=time_df['Sales'], mode='lines+markers', name='Sales', line=dict(color='blue')))
fig.add_trace(go.Scatter(x=time_df['Order Date'], y=time_df['Profit'], mode='lines+markers', name='Profit', line=dict(color='green')))
fig.update_layout(title="Monthly Sales vs Profit", xaxis_title="Date", yaxis_title="Amount (₹)")
st.plotly_chart(fig, use_container_width=True)

# 🔮 AI Prediction for Future Sales & Profit
st.markdown("### 🤖 AI Prediction (Next 3 Months Forecast)")
time_df['Month'] = time_df['Order Date'].dt.month
time_df['Year'] = time_df['Order Date'].dt.year

X = time_df[['Month', 'Year']]
y_sales = time_df['Sales']
y_profit = time_df['Profit']

model_sales = LinearRegression().fit(X, y_sales)
model_profit = LinearRegression().fit(X, y_profit)

latest_year = time_df['Year'].max()
latest_month = time_df[time_df['Year'] == latest_year]['Month'].max()

forecast = []
for i in range(1, 4):
    next_month = (latest_month + i - 1) % 12 + 1
    next_year = latest_year + ((latest_month + i - 1) // 12)
    pred_sales = model_sales.predict([[next_month, next_year]])[0]
    pred_profit = model_profit.predict([[next_month, next_year]])[0]
    forecast.append([f"{next_month}/{next_year}", pred_sales, pred_profit])

forecast_df = pd.DataFrame(forecast, columns=["Month-Year", "Predicted Sales", "Predicted Profit"])
st.dataframe(forecast_df)

fig_forecast = px.line(forecast_df, x="Month-Year", y=["Predicted Sales", "Predicted Profit"],
                       markers=True, title="Predicted Sales & Profit (Next 3 Months)")
st.plotly_chart(fig_forecast, use_container_width=True)

# 🧠 Correlation Heatmap
st.markdown("### 🧠 Correlation Heatmap (EDA)")
corr = filtered[['Sales', 'Profit', 'Discount', 'Quantity']].corr()
fig_heatmap = px.imshow(corr, text_auto=True, title="Correlation Heatmap", color_continuous_scale="viridis")
st.plotly_chart(fig_heatmap, use_container_width=True)

# 🌍 Regional Sales Distribution
st.markdown("### 🌍 Sales Distribution by Region")
region_sales = filtered.groupby('Region')['Sales'].sum().reset_index()
fig_pie = px.pie(region_sales, names='Region', values='Sales', hole=0.4, title="Regional Sales Split")
st.plotly_chart(fig_pie, use_container_width=True)

# 🏆 Top Products Table
st.markdown("### 🏆 Top Performing Products")
top_products = filtered.groupby('Product Name')[['Sales', 'Profit']].sum().sort_values('Sales', ascending=False).head(10)
st.dataframe(top_products.style.background_gradient(cmap='Blues'))

# ⬇️ Download Option
st.download_button(
    label="📥 Download Filtered Data as CSV",
    data=filtered.to_csv(index=False).encode('utf-8'),
    file_name='filtered_superstore_data.csv',
    mime='text/csv'
)

# ✨ Footer
st.markdown("---")
st.caption("🚀 Developed by **Shivam Yadav** | Advanced AI Predictive Analytics | © 2025")




#cd C:\Users\shiva\OneDrive\Desktop\AI_Predictive_Analyticsstreamlit run app/dashboard_ultimate.py
