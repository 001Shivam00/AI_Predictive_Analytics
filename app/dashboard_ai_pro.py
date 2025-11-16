# dashboard_ai_pro.py
import os
import io
import warnings
import random

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, IsolationForest
from xgboost import XGBRegressor
from sklearn.cluster import KMeans
from sklearn.metrics import mean_squared_error, r2_score

from prophet import Prophet

# Google Gemini
import google.generativeai as genai

warnings.filterwarnings("ignore")

# ----------------------------
# CONFIG / GEMINI SETUP
# ----------------------------
import google.generativeai as genai

model = None

GEN_API_KEY = "AIzaSyB2Md6oIwPYBxTka5oPrDnTWYX2ulTixWY"   # 

try:
    genai.configure(api_key=GEN_API_KEY)
    model = genai.GenerativeModel("models/gemini-1.5-pro")
except Exception as e:
    st.warning(f"Gemini error: {e}")
# ----------------------------
# CONFIG / GEMINI SETUP (FIXED)
# ----------------------------
import google.generativeai as genai

model = None  # <<< IMPORTANT: MODEL WILL ALWAYS EXIST

GEN_API_KEY = os.getenv("GOOGLE_API_KEY")

if not GEN_API_KEY:
    st.warning("⚠️ GOOGLE_API_KEY not found. Gemini Q&A disabled.")
else:
    try:
        genai.configure(api_key=GEN_API_KEY)

        # Most stable model for API v1beta
        GEMINI_MODEL_NAME = "models/gemini-1.5-pro"

        model = genai.GenerativeModel(GEMINI_MODEL_NAME)

    except Exception as e:
        model = None
        st.warning(f"⚠️ Gemini initialization failed: {e}")

# ----------------------------
# PAGE SETUP
# ----------------------------
st.set_page_config(page_title="AI Superstore Predictive Dashboard", layout="wide")
st.title("🧠 AI-Powered Superstore Predictive Analytics")

# ----------------------------
# LOAD DATA
# ----------------------------
@st.cache_data
def load_data():
    path = r"C:\Users\shiva\OneDrive\Desktop\AI_Predictive_Analytics\data\superstore_sales.csv"
    if not os.path.exists(path):
        st.error(f"Data file not found at {path}")
        st.stop()
    df = pd.read_csv(path, encoding='latin1')
    df.columns = [c.strip() for c in df.columns]
    if 'Order Date' in df.columns:
        df['Order Date'] = pd.to_datetime(df['Order Date'], errors='coerce')
    if 'Ship Date' in df.columns:
        df['Ship Date'] = pd.to_datetime(df['Ship Date'], errors='coerce')
    if 'Sales' in df.columns and 'Profit' in df.columns:
        df = df.dropna(subset=['Sales', 'Profit'])
    df = df.drop_duplicates()
    if 'Sales' in df.columns and 'Profit' in df.columns:
        df['Profit Margin'] = df['Profit'] / df['Sales'].replace({0: np.nan})
    else:
        df['Profit Margin'] = np.nan
    return df

df = load_data()
st.success("✅ Data Loaded Successfully!")

# ----------------------------
# SIDEBAR FILTERS
# ----------------------------
st.sidebar.header("Filters")
region_opts = sorted(df['Region'].dropna().unique().tolist()) if 'Region' in df.columns else []
category_opts = sorted(df['Category of Goods'].dropna().unique().tolist()) if 'Category of Goods' in df.columns else []
years_opts = sorted(df['Order Date'].dt.year.dropna().unique().tolist()) if 'Order Date' in df.columns else []

region = st.sidebar.selectbox("Select Region", options=['All'] + region_opts)
category = st.sidebar.selectbox("Select Category", options=['All'] + category_opts)
year = st.sidebar.selectbox("Select Year", options=['All'] + years_opts)

st.sidebar.markdown("### 🔍 Search Product")
search_term = st.sidebar.text_input("Product Name contains (optional)")

filtered = df.copy()
if region != 'All' and 'Region' in df.columns:
    filtered = filtered[filtered['Region'] == region]
if category != 'All' and 'Category of Goods' in df.columns:
    filtered = filtered[filtered['Category of Goods'] == category]
if year != 'All' and 'Order Date' in df.columns:
    filtered = filtered[filtered['Order Date'].dt.year == year]
if search_term and 'Product Name' in df.columns:
    filtered = filtered[filtered['Product Name'].str.contains(search_term, case=False, na=False)]

# ----------------------------
# KPI METRICS
# ----------------------------
st.markdown("### Key Insights Overview")
col1, col2, col3, col4 = st.columns(4)
total_sales = filtered['Sales'].sum() if 'Sales' in filtered.columns else 0
total_profit = filtered['Profit'].sum() if 'Profit' in filtered.columns else 0
avg_margin = filtered['Profit Margin'].mean() if 'Profit Margin' in filtered.columns else 0
orders = filtered['Order ID'].nunique() if 'Order ID' in filtered.columns else filtered.shape[0]
col1.metric("💰 Total Sales", f"₹{total_sales:,.0f}")
col2.metric("📈 Total Profit", f"₹{total_profit:,.0f}")
col3.metric("💹 Profit Margin", f"{avg_margin*100:.2f}%")
col4.metric("📦 Orders", f"{orders:,}")

# ----------------------------
# TOP PERFORMERS
# ----------------------------
st.markdown("### Top Performers")
c1, c2 = st.columns(2)
if 'City' in filtered.columns:
    top_city = filtered.groupby('City')['Sales'].sum().idxmax()
    c1.success(f"🏙 Top City by Sales: {top_city}")
else:
    c1.warning("City column not found")
if 'Sub-Category' in filtered.columns:
    top_subcat = filtered.groupby('Sub-Category')['Sales'].sum().idxmax()
    c2.info(f"📦 Top Sub-Category: {top_subcat}")
else:
    c2.warning("Sub-Category column not found")

# ----------------------------
# MONTHLY TRENDS
# ----------------------------
st.markdown("### Monthly Sales Trend")
if 'Order Date' in filtered.columns:
    monthly = filtered.groupby(filtered['Order Date'].dt.to_period('M'))[['Sales', 'Profit']].sum().reset_index()
    monthly['Order Date'] = monthly['Order Date'].dt.to_timestamp()
    fig = px.line(monthly, x='Order Date', y=['Sales', 'Profit'], markers=True, title="Monthly Sales vs Profit")
    st.plotly_chart(fig, use_container_width=True)
else:
    st.info("Order Date not available for monthly trends")
    monthly = pd.DataFrame(columns=['Order Date','Sales','Profit'])

# ----------------------------
# MODEL COMPARISON
# ----------------------------
st.markdown("### AI Model Comparison — Predict Future Sales")
if len(monthly) >= 6:
    monthly['Month'] = monthly['Order Date'].dt.month
    monthly['Year'] = monthly['Order Date'].dt.year
    X = monthly[['Month','Year']]
    y = monthly['Sales']
    X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2, random_state=42)

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
        "XGBoost": XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=42)
    }

    results = []
    for name, m in models.items():
        try:
            m.fit(X_train, y_train)
            y_pred = m.predict(X_test)
            r2 = r2_score(y_test, y_pred)
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            results.append({"Model": name, "R² Score": r2, "RMSE": rmse})
        except Exception:
            results.append({"Model": name, "R² Score": np.nan, "RMSE": np.nan})

    results_df = pd.DataFrame(results).sort_values("R² Score", ascending=False)
    st.dataframe(results_df.style.background_gradient(cmap='Greens'))
else:
    st.info("Not enough monthly points to train models (need >=6).")
    results_df = pd.DataFrame(columns=["Model","R² Score","RMSE"])

# ----------------------------
# ACTUAL vs PREDICTED (best model)
# ----------------------------
if not results_df.empty and results_df["R² Score"].notna().any():
    best_model_name = results_df.iloc[0]["Model"]
    best_model = models[best_model_name]
    best_model.fit(X_train, y_train)
    y_pred_best = best_model.predict(X_test)
    st.markdown(f"### Actual vs Predicted — {best_model_name}")
    compare_df = pd.DataFrame({"Actual": y_test.values, "Predicted": y_pred_best})
    fig_comp = px.scatter(compare_df, x="Actual", y="Predicted", title="Actual vs Predicted")
    st.plotly_chart(fig_comp, use_container_width=True)

# ----------------------------
# FORECAST (fallback using best_model)
# ----------------------------
st.markdown("### Forecast (Next 3 Months)")
if 'Year' in monthly.columns and 'Month' in monthly.columns and not results_df.empty:
    latest_year = monthly['Year'].max()
    latest_month = monthly[monthly['Year']==latest_year]['Month'].max()
    future_months, future_sales = [], []
    for i in range(1,4):
        nm = (latest_month + i - 1) % 12 + 1
        ny = latest_year + ((latest_month + i - 1)//12)
        val = best_model.predict([[nm, ny]])[0]
        future_months.append(f"{nm}/{ny}")
        future_sales.append(val)
    forecast_df = pd.DataFrame({"Month-Year": future_months, "Predicted Sales": future_sales})
    st.dataframe(forecast_df)
    fig_forecast = px.bar(forecast_df, x="Month-Year", y="Predicted Sales", text_auto=".2s")
    st.plotly_chart(fig_forecast, use_container_width=True)

# ----------------------------
# ANOMALY DETECTION
# ----------------------------
st.markdown("### Anomaly Detection (Monthly)")
if not monthly.empty:
    iso = IsolationForest(contamination=0.05, random_state=42)
    monthly['Anomaly'] = iso.fit_predict(monthly[['Sales']].fillna(0))
    monthly['Anomaly_flag'] = monthly['Anomaly'].map({1:'Normal', -1:'Anomaly'})
    fig_anom = px.scatter(monthly, x='Order Date', y='Sales', color='Anomaly_flag', title="Monthly Anomalies")
    st.plotly_chart(fig_anom, use_container_width=True)

# ----------------------------
# CUSTOMER SEGMENTATION
# ----------------------------
st.markdown("### Customer Segmentation (KMeans)")
if 'Customer ID' in df.columns:
    cust = df.groupby('Customer ID')[['Sales','Profit']].sum().reset_index().dropna()
    if len(cust) >= 3:
        k = st.slider("Number of clusters", 2, 6, value=3)
        kmeans = KMeans(n_clusters=k, random_state=42)
        cust['cluster'] = kmeans.fit_predict(cust[['Sales','Profit']])
        fig_cluster = px.scatter(cust, x='Sales', y='Profit', color='cluster', hover_data=['Customer ID'], title="Customer Segments")
        st.plotly_chart(fig_cluster, use_container_width=True)

# ----------------------------
# CORRELATION HEATMAP
# ----------------------------
st.markdown("### Correlation Heatmap")
num_cols = [c for c in filtered.columns if filtered[c].dtype in [np.float64, np.int64]]
corr_cols = [c for c in ['Sales','Profit','Discount','Quantity','Profit Margin'] if c in num_cols]
if corr_cols:
    corr = filtered[corr_cols].corr()
    fig, ax = plt.subplots(figsize=(6,4))
    sns.heatmap(corr, annot=True, cmap="Blues", ax=ax)
    st.pyplot(fig)

# ----------------------------
# AI-Generated Insights (simple rules)
# ----------------------------
st.markdown("### AI-Generated Business Insights")
if 'Region' in df.columns:
    try:
        best_region = df.groupby("Region")["Profit"].sum().idxmax()
        worst_region = df.groupby("Region")["Profit"].sum().idxmin()
    except Exception:
        best_region = worst_region = "N/A"
else:
    best_region = worst_region = "N/A"

ai_text = f"""
- Most Profitable Region: {best_region}
- Least Profitable Region: {worst_region}
- High discounts (>20%) can reduce margins.
"""
st.info(ai_text)

# ----------------------------
# PRODUCT INSIGHTS
# ----------------------------
st.markdown("### Top Profitable Products")
if 'Product Name' in filtered.columns:
    prod = filtered.groupby('Product Name')[['Sales','Profit']].sum().sort_values('Profit', ascending=False).head(10)
    fig_prod = px.bar(prod, x=prod.index, y='Profit', title="Top 10 Profitable Products")
    st.plotly_chart(fig_prod, use_container_width=True)

# ----------------------------
# ADVANCED PROPHET FORECAST
# ----------------------------
st.markdown("### Prophet Forecast (3 months)")
if not monthly.empty:
    prophet_df = monthly.rename(columns={"Order Date":"ds","Sales":"y"})[['ds','y']]
    try:
        m = Prophet(yearly_seasonality=True, daily_seasonality=False)
        m.fit(prophet_df)
        future = m.make_future_dataframe(periods=90)
        forecast = m.predict(future)
        fig_prophet = px.line(forecast, x='ds', y='yhat', title='Prophet Forecast')
        st.plotly_chart(fig_prophet, use_container_width=True)
    except Exception as e:
        st.warning(f"Prophet error: {e}")

# ----------------------------
# ADVANCED MULTI FILTERS (sidebar) - override earlier simple filters
# ----------------------------
st.sidebar.markdown("### Advanced multi-filters (override)")
region_filter = st.sidebar.multiselect("Regions", options=df['Region'].unique() if 'Region' in df.columns else [], default=df['Region'].unique() if 'Region' in df.columns else [])
category_filter = st.sidebar.multiselect("Categories", options=df['Category of Goods'].unique() if 'Category of Goods' in df.columns else [], default=df['Category of Goods'].unique() if 'Category of Goods' in df.columns else [])
year_filter = st.sidebar.multiselect("Years", options=df['Order Date'].dt.year.unique() if 'Order Date' in df.columns else [], default=df['Order Date'].dt.year.unique() if 'Order Date' in df.columns else [])

# apply these multi-filters
try:
    filtered = df[
        (df['Region'].isin(region_filter)) &
        (df['Category of Goods'].isin(category_filter)) &
        (df['Order Date'].dt.year.isin(year_filter))
    ]
except Exception:
    pass

# ----------------------------
# GEMINI Q&A (safe prompt-based, no code execution)
# ----------------------------
st.subheader("🤖 Ask AI From Your Data (Gemini)")

user_q = st.text_input("Ask anything about your sales data (e.g., 'Top 5 products by profit?')")

def build_data_summary(df, max_products=8):
    # small, helpful summary to send to Gemini
    lines = []
    if 'Sales' in df.columns:
        lines.append(f"Total Sales: {df['Sales'].sum():.2f}")
    if 'Profit' in df.columns:
        lines.append(f"Total Profit: {df['Profit'].sum():.2f}")
    if 'Region' in df.columns:
        top_region = df.groupby('Region')['Sales'].sum().idxmax()
        lines.append(f"Top Region by Sales: {top_region}")
    if 'Category of Goods' in df.columns:
        top_cats = df.groupby('Category of Goods')['Sales'].sum().nlargest(5)
        lines.append("Top Categories by Sales: " + ", ".join([f"{i}({int(v)})" for i,v in top_cats.items()]))
    if 'Product Name' in df.columns:
        top_prod = df.groupby('Product Name')['Profit'].sum().nlargest(max_products)
        prod_str = "; ".join([f"{i}({int(v)})" for i,v in top_prod.items()])
        lines.append("Top Products by Profit: " + prod_str)
    if 'Order Date' in df.columns:
        min_d = df['Order Date'].min().date()
        max_d = df['Order Date'].max().date()
        lines.append(f"Date Range: {min_d} to {max_d}")
    return "\n".join(lines)

def ask_gemini(question, df):
    if model is None:
        return "❌ Gemini model not initialized. Check your API key & model name."

    try:
        summary = build_data_summary(df)
        prompt = f"""
You are a data analyst. Use this data summary and answer clearly.

Dataset summary:
{summary}

Question: {question}
"""
        resp = model.generate_content(prompt)

        if hasattr(resp, "text"):
            return resp.text
        elif getattr(resp, "candidates", None):
            return resp.candidates[0].content[0].text
        else:
            return str(resp)

    except Exception as e:
        return f"❌ Gemini API error: {e}"


if st.button("Get Answer"):
    if not user_q:
        st.warning("Please type a question first.")
    else:
        with st.spinner("Gemini is processing..."):
            ans = ask_gemini(user_q, filtered if not filtered.empty else df)
            st.markdown("**AI Answer:**")
            st.write(ans)


# ----------------------------
# DOWNLOAD & FOOTER
# ----------------------------
st.markdown("---")
if not filtered.empty:
    csv = filtered.to_csv(index=False).encode('utf-8')
    st.download_button("📥 Download Filtered Data (CSV)", data=csv, file_name="filtered_superstore.csv", mime="text/csv")
st.caption("🚀 Developed by Shivam Yadav | AI Predictive Analytics Dashboard | © 2025")
