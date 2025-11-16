import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings("ignore")

# 🎯 App Title
st.set_page_config(page_title="AI-Powered Superstore Dashboard", layout="wide")
st.title("🧠 AI-Powered Superstore Sales Dashboard (India Edition)")

# 📂 Load Data
@st.cache_data
def load_data():
    path = "C:/Users/shiva/OneDrive/Desktop/AI_Predictive_Analytics/data/superstore_sales.csv"
    df = pd.read_csv(path, encoding="latin1")
    df['Order Date'] = pd.to_datetime(df['Order Date'])
    df['Ship Date'] = pd.to_datetime(df['Ship Date'])
    df.dropna(subset=['Sales', 'Profit'], inplace=True)
    df.drop_duplicates(inplace=True)
    return df

# Load
df = load_data()
st.success("✅ Data Loaded Successfully!")

# 🧭 Sidebar Filters
st.sidebar.header("📂 Filter Options")
regions = ['All'] + sorted(df['Region'].dropna().unique().tolist())
region = st.sidebar.selectbox("Select Region", options=regions)

if region != "All":
    df = df[df['Region'] == region]

# 🧾 Data Overview
st.subheader("📈 Dataset Preview")
st.dataframe(df.head())

# 🔍 Auto column detection for 'Category'
category_column = None
for col in df.columns:
    if 'Category' in col:
        category_column = col
        break

# 💼 Sales by Category
st.subheader("💼 Sales by Category")
if category_column:
    cat_sales = df.groupby(category_column)['Sales'].sum().sort_values(ascending=False)
    fig = px.bar(cat_sales, x=cat_sales.index, y=cat_sales.values,
                 title=f"Sales by {category_column}", text_auto=True)
    st.plotly_chart(fig, use_container_width=True)
else:
    st.warning("⚠️ No column found containing 'Category' in the dataset!")

# 📊 Monthly Sales Trend
st.subheader("📊 Monthly Sales Trend")
monthly_sales = df.groupby(df['Order Date'].dt.to_period('M'))['Sales'].sum().reset_index()
monthly_sales['Order Date'] = monthly_sales['Order Date'].dt.to_timestamp()
fig2 = px.line(monthly_sales, x='Order Date', y='Sales', markers=True,
               title="Monthly Sales Trend", template="plotly_white")
st.plotly_chart(fig2, use_container_width=True)

# 💰 Top 10 Products by Sales
st.subheader("🏆 Top 10 Products by Sales")
top_products = df.groupby('Product Name')['Sales'].sum().nlargest(10).sort_values()
fig3 = px.bar(top_products, x=top_products.values, y=top_products.index,
              orientation='h', text_auto=True, title="Top 10 Products by Sales")
st.plotly_chart(fig3, use_container_width=True)

# 🤖 Predict Next Month Sales (AI Feature)
st.subheader("🤖 Predict Next Month’s Sales (AI-Powered)")

monthly_sales['Month'] = monthly_sales['Order Date'].dt.month
monthly_sales['Year'] = monthly_sales['Order Date'].dt.year

X = monthly_sales[['Month', 'Year']]
y = monthly_sales['Sales']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(X_train, y_train)

# Predict next month
latest_year = monthly_sales['Year'].max()
latest_month = monthly_sales[monthly_sales['Year'] == latest_year]['Month'].max()

if latest_month == 12:
    next_month, next_year = 1, latest_year + 1
else:
    next_month, next_year = latest_month + 1, latest_year

predicted_sales = model.predict([[next_month, next_year]])[0]

st.success(f"📅 Predicted Sales for {next_month}/{next_year}: ₹{predicted_sales:,.2f}")

# 🌍 Sales by Region Pie Chart
st.subheader("🌍 Sales Distribution by Region")
region_sales = df.groupby('Region')['Sales'].sum().reset_index()
fig4 = px.pie(region_sales, names='Region', values='Sales', title="Sales by Region")
st.plotly_chart(fig4, use_container_width=True)

st.caption("🚀 Developed by Shivam Yadav | AI Predictive Analytics Project")
  

# $path = Get-ChildItem -Path "C:\Users\shiva\OneDrive\Desktop\AI_Predictive_Analytics" -Recurse -Filter "dashboard.py" | Select-Object -First 1 -ExpandProperty DirectoryName; if ($path) { Set-Location $path; Write-Host "📂 Moved to: $path"; streamlit run dashboard.py } else { Write-Host "❌ dashboard.py not found in project folder!" }




