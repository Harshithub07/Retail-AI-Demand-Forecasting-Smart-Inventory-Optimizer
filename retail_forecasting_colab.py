# ============================================================================
# 🛒 RETAIL DEMAND FORECASTING & SMART INVENTORY OPTIMIZATION SYSTEM
# ============================================================================
# Academic ML Project — Designed for Google Colab
# Uses REAL Kaggle dataset (Store Item Demand) via DIRECT UPLOAD
# Copy each section (separated by ===) into a separate Colab cell.
# ============================================================================


# ============================================================================
# 📦 CELL 1: SETUP & INSTALLATION
# ============================================================================

!pip install xgboost plotly scikit-learn pandas numpy matplotlib seaborn joblib opendatasets --quiet

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
import os
import joblib
import io
from datetime import datetime, timedelta

from sklearn.model_selection import TimeSeriesSplit
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb

warnings.filterwarnings('ignore')
pd.set_option('display.max_columns', 50)
np.random.seed(42)

print("✅ All libraries imported successfully!")
print(f"   NumPy: {np.__version__}")
print(f"   Pandas: {pd.__version__}")
print(f"   XGBoost: {xgb.__version__}")


# ============================================================================
# 📊 CELL 2: LOAD DATASET (DIRECT UPLOAD)
# ============================================================================
# PROCEDURE:
# 1. Download train.csv from: https://www.kaggle.com/c/demand-forecasting-kernels-only/data
# 2. Run this cell.
# 3. Click the 'Choose Files' button that appears in the cell output.
# 4. Select 'train.csv' from your computer.

USE_REAL_DATA = True  # Set to False to use synthetic data instead

def load_interactive_dataset():
    """Opens an upload dialog and loads the uploaded train.csv."""
    from google.colab import files
    import io

    print("📤 Select your 'train.csv' file:")
    uploaded = files.upload()

    if 'train.csv' not in uploaded:
        print("❌ Error: No file uploaded or wrong filename. Please select 'train.csv'.")
        return None

    print("📖 Loading data...")
    df = pd.read_csv(io.BytesIO(uploaded['train.csv']))
    
    # Rename columns to match project
    df = df.rename(columns={'store': 'store_id', 'item': 'product_id'})
    df['date'] = pd.to_datetime(df['date'])
    
    # Subset to 5 stores and 10 items for performance
    selected_stores = [1, 2, 3, 4, 5]
    selected_products = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    df = df[df['store_id'].isin(selected_stores) & df['product_id'].isin(selected_products)].copy()
    
    print(f"✅ Real dataset loaded: {df.shape[0]:,} rows")
    return df

def generate_synthetic_dataset():
    """Fallback: Generate a realistic synthetic retail sales dataset."""
    print("🎨 Generating synthetic dataset (Fallback)...")
    np.random.seed(42)
    stores, products = [1, 2, 3, 4, 5], list(range(1, 11))
    start_date, end_date = pd.Timestamp('2013-01-01'), pd.Timestamp('2017-12-31')
    dates = pd.date_range(start_date, end_date, freq='D')
    rows = []
    for s_id in stores:
        for p_id in products:
            base = {1:40, 2:35, 3:50, 4:25, 5:45, 6:30, 7:55, 8:38, 9:20, 10:28}[p_id] * {1:1.0, 2:1.3, 3:0.8, 4:1.1, 5:0.9}[s_id]
            for date in dates:
                mult = 1 + 0.15*np.sin(2*np.pi*(date.dayofyear-60)/365) + (0.2 if date.dayofweek>=5 else 0) + np.random.normal(0,0.1)
                rows.append({'date':date, 'store_id':s_id, 'product_id':p_id, 'sales':int(max(0,base*mult))})
    return pd.DataFrame(rows)

# ─── Execute Loading ───
if USE_REAL_DATA:
    df = load_interactive_dataset()
    if df is not None:
        DATA_SOURCE = "Kaggle (Direct Upload)"
    else:
        print("⚠️  Upload failed. Falling back to synthetic data...")
        df = generate_synthetic_dataset()
        DATA_SOURCE = "Synthetic (Fallback)"
else:
    df = generate_synthetic_dataset()
    DATA_SOURCE = "Synthetic"

print(f"\n📊 DATA SOURCE: {DATA_SOURCE}")
if df is not None:
    print(f"   Date range: {df['date'].min().date()} to {df['date'].max().date()}")
    print(f"   Stores: {df['store_id'].nunique()} | Products: {df['product_id'].nunique()}")
    df.head()


# ============================================================================
# 📊 CELL 3: ENHANCE DATASET WITH BUSINESS FEATURES
# ============================================================================
# The real Kaggle dataset only has: date, store_id, product_id, sales
# We enhance it with realistic business features:
#   - Product names and categories
#   - Prices with natural variation
#   - Discounts and promotions
#   - Holiday flags
# This is standard practice when external data isn't available.

print("🔧 ENHANCING DATASET WITH BUSINESS FEATURES")
print("=" * 60)

# ─── Product mapping (assign names and categories) ───
product_info = {
    1:  {'name': 'Milk',       'category': 'Dairy',         'base_price': 3.50},
    2:  {'name': 'Bread',      'category': 'Bakery',        'base_price': 2.80},
    3:  {'name': 'Eggs',       'category': 'Dairy',         'base_price': 4.20},
    4:  {'name': 'Chicken',    'category': 'Meat',          'base_price': 8.50},
    5:  {'name': 'Rice',       'category': 'Grains',        'base_price': 5.00},
    6:  {'name': 'Pasta',      'category': 'Grains',        'base_price': 3.20},
    7:  {'name': 'Juice',      'category': 'Beverages',     'base_price': 4.50},
    8:  {'name': 'Chips',      'category': 'Snacks',        'base_price': 3.80},
    9:  {'name': 'Detergent',  'category': 'Household',     'base_price': 12.00},
    10: {'name': 'Shampoo',    'category': 'Personal Care', 'base_price': 7.50},
}

# Add product names and categories
df['product_name'] = df['product_id'].map(lambda x: product_info[x]['name'])
df['category'] = df['product_id'].map(lambda x: product_info[x]['category'])
print("✅ Added product names and categories")

# ─── Add price with realistic variation ───
np.random.seed(42)
base_prices = df['product_id'].map(lambda x: product_info[x]['base_price'])
price_trend = 1 + 0.00005 * (df['date'] - df['date'].min()).dt.days  # slight inflation
price_noise = np.random.uniform(-0.08, 0.08, size=len(df))
df['price'] = (base_prices * price_trend * (1 + price_noise)).round(2)
print("✅ Added prices with inflation trend and daily variation")

# ─── Add promotions (~15% of days, varies by store) ───
np.random.seed(42)
df['promotion'] = (np.random.random(len(df)) < 0.15).astype(int)
print(f"✅ Added promotions ({df['promotion'].mean()*100:.1f}% of days)")

# ─── Add discounts (higher during promotions) ───
np.random.seed(42)
discount_vals = np.where(
    df['promotion'] == 1,
    np.random.uniform(0.10, 0.30, size=len(df)),          # 10-30% during promos
    np.random.choice([0, 0, 0, 0.05, 0.10], size=len(df), # occasional small discounts
                     p=[0.6, 0.15, 0.1, 0.1, 0.05])
)
df['discount'] = discount_vals.round(2)
print(f"✅ Added discounts (avg: {df['discount'].mean()*100:.1f}%)")

# ─── Add holiday flags ───
# Major US holidays across all years in the dataset
holiday_month_days = [
    (1, 1), (1, 15), (2, 14), (5, 28), (7, 4), (9, 4),
    (10, 31), (11, 23), (11, 24), (12, 24), (12, 25), (12, 31)
]
holiday_set = set()
for year in df['date'].dt.year.unique():
    for m, d in holiday_month_days:
        try:
            holiday_set.add(pd.Timestamp(year=year, month=m, day=d))
        except:
            pass
df['is_holiday'] = df['date'].isin(holiday_set).astype(int)
print(f"✅ Added holiday flags ({df['is_holiday'].sum():,} holiday-days)")

# ─── INJECT ELASTICITY INTO HISTORICAL SALES ───
# Crucial Step: The original Kaggle dataset 'sales' column has no knowledge of the randomly 
# generated prices and discounts above. If we train the model now, it will learn that 
# price and discount have no effect on sales! We must mathematically adjust the sales 
# volume to simulate real-world economic elasticity so the XGBoost model can learn it.

# 1. Price Elasticity: Higher price = lower sales (-1.5 elasticity multiplier)
price_ratio = df['price'] / base_prices
price_multiplier = 1 - ((price_ratio - 1) * 1.5)
price_multiplier = price_multiplier.clip(lower=0.4) # Prevent negative/zero sales

# 2. Discount, Promotion, and Holiday Elasticity
discount_multiplier = 1 + (df['discount'] * 2.0)  # 20% discount = 40% more sales
promo_multiplier = 1 + (df['promotion'] * 0.25)   # Promotion active = 25% more sales
holiday_multiplier = 1 + (df['is_holiday'] * 0.35) # Holiday = 35% more sales

# Apply all multipliers to the original base sales
df['sales'] = (df['sales'] * price_multiplier * discount_multiplier * promo_multiplier * holiday_multiplier).astype(int)
print("✅ Injected market elasticity (price, discount, promotion, holiday) into sales data")

# Sort by time (CRITICAL for time-series)
df = df.sort_values(['store_id', 'product_id', 'date']).reset_index(drop=True)
print("✅ Data sorted by store → product → date")

print(f"\n📋 Enhanced dataset: {df.shape[0]:,} rows × {df.shape[1]} columns")
print(f"   Columns: {list(df.columns)}")
df.head(10)


# ============================================================================
# 🔍 CELL 4: EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================================

print("📊 EXPLORATORY DATA ANALYSIS")
print("=" * 60)
print(f"\nDataset shape: {df.shape}")
print(f"\nColumn types:\n{df.dtypes}")
print(f"\nStatistics:\n")
display(df.describe().round(2))

# Missing values check
print(f"\n❌ Missing values:\n{df.isnull().sum()}")

# ─── Visualizations ───
fig = make_subplots(rows=2, cols=2,
    subplot_titles=('Sales Distribution', 'Average Sales by Product',
                    'Average Sales by Store', 'Daily Average Sales Trend'))

# 1. Sales distribution
fig.add_trace(go.Histogram(x=df['sales'], nbinsx=50, marker_color='#6366f1',
    name='Sales'), row=1, col=1)

# 2. Sales by product
product_sales = df.groupby('product_name')['sales'].mean().sort_values(ascending=True)
fig.add_trace(go.Bar(x=product_sales.values, y=product_sales.index, orientation='h',
    marker_color='#8b5cf6', name='Avg Sales'), row=1, col=2)

# 3. Sales by store
store_sales = df.groupby('store_id')['sales'].mean()
fig.add_trace(go.Bar(x=store_sales.index.astype(str), y=store_sales.values,
    marker_color='#a78bfa', name='Store Sales'), row=2, col=1)

# 4. Daily average trend
daily_avg = df.groupby('date')['sales'].mean().reset_index()
fig.add_trace(go.Scatter(x=daily_avg['date'], y=daily_avg['sales'],
    mode='lines', line=dict(color='#6366f1', width=1), name='Daily Avg'), row=2, col=2)

fig.update_layout(height=700, title_text="📊 Exploratory Data Analysis",
    showlegend=False, template='plotly_dark')
fig.show()

# Correlations
print("\n📈 Correlation with Sales:")
for col in ['price', 'discount', 'promotion', 'is_holiday']:
    print(f"   {col:15s} ↔ Sales: {df[col].corr(df['sales']):+.4f}")


# ============================================================================
# 🔧 CELL 5: DATA PREPROCESSING
# ============================================================================

print("🔧 DATA PREPROCESSING")
print("=" * 60)

# 1. Ensure date is datetime
df['date'] = pd.to_datetime(df['date'])
print("✅ Date column confirmed as datetime")

# 2. Sort by time (already done, but reinforcing)
df = df.sort_values(['store_id', 'product_id', 'date']).reset_index(drop=True)
print("✅ Data sorted chronologically (critical for time-series!)")

# 3. Encode categorical variables
le_category = LabelEncoder()
df['category_encoded'] = le_category.fit_transform(df['category'])

le_product = LabelEncoder()
df['product_encoded'] = le_product.fit_transform(df['product_name'])

print(f"✅ Encoded 'category' ({df['category'].nunique()} unique) and 'product_name' ({df['product_name'].nunique()} unique)")

# 4. Handle any potential missing values
if df.isnull().any().any():
    before = len(df)
    df = df.dropna()
    print(f"✅ Dropped {before - len(df)} rows with missing values")
else:
    print("✅ No missing values found")

print(f"\n📋 Preprocessed shape: {df.shape[0]:,} rows × {df.shape[1]} columns")


# ============================================================================
# ⭐ CELL 6: FEATURE ENGINEERING (30 FEATURES)
# ============================================================================

def create_features(df):
    """
    Creates 30+ features for demand forecasting.
    """
    df = df.copy()

    # Time-based
    df['day'] = df['date'].dt.day
    df['month'] = df['date'].dt.month
    df['year'] = df['date'].dt.year
    df['day_of_week'] = df['date'].dt.dayofweek
    df['week_of_year'] = df['date'].dt.isocalendar().week.astype(int)
    df['quarter'] = df['date'].dt.quarter
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
    df['is_month_start'] = df['date'].dt.is_month_start.astype(int)
    df['is_month_end'] = df['date'].dt.is_month_end.astype(int)
    df['season'] = df['month'].map({12: 1, 1: 1, 2: 1, 3: 2, 4: 2, 5: 2, 6: 3, 7: 3, 8: 3, 9: 4, 10: 4, 11: 4})
    df['day_of_year'] = df['date'].dt.dayofyear

    # Lags
    for lag in [1, 7, 14, 30]:
        df[f'sales_lag_{lag}'] = df.groupby(['store_id', 'product_id'])['sales'].shift(lag)

    # Rolling
    for window in [7, 14, 30]:
        grp = df.groupby(['store_id', 'product_id'])['sales']
        df[f'rolling_mean_{window}'] = grp.transform(lambda x: x.shift(1).rolling(window, min_periods=1).mean())
        df[f'rolling_std_{window}'] = grp.transform(lambda x: x.shift(1).rolling(window, min_periods=1).std())

    grp = df.groupby(['store_id', 'product_id'])['sales']
    df['rolling_min_7'] = grp.transform(lambda x: x.shift(1).rolling(7, min_periods=1).min())
    df['rolling_max_7'] = grp.transform(lambda x: x.shift(1).rolling(7, min_periods=1).max())

    # Business
    product_avg_price = df.groupby('product_id')['price'].transform('mean')
    df['price_ratio'] = df['price'] / product_avg_price
    df['effective_price'] = df['price'] * (1 - df['discount'])
    df['price_discount_interaction'] = df['price'] * df['discount']
    df['demand_volatility'] = df['rolling_std_7'] / (df['rolling_mean_7'] + 1)
    df['sales_momentum'] = df['rolling_mean_7'] - df['rolling_mean_30']
    
    # Simple weekend/holiday flag
    df['weekend_or_holiday'] = ((df['is_weekend'] == 1) | (df['is_holiday'] == 1)).astype(int)

    return df


print("⭐ Creating 30 features...")
df = create_features(df)
df = df.dropna().reset_index(drop=True)
print(f"✅ Features created! Final dataset: {df.shape[0]:,} rows")

# ─── List all features ───
feature_cols = [
    'store_id', 'product_id', 'price', 'discount', 'promotion', 'is_holiday',
    'category_encoded', 'product_encoded',
    'day', 'month', 'year', 'day_of_week', 'week_of_year', 'quarter',
    'is_weekend', 'is_month_start', 'is_month_end', 'season', 'day_of_year',
    'sales_lag_1', 'sales_lag_7', 'sales_lag_14', 'sales_lag_30',
    'rolling_mean_7', 'rolling_mean_14', 'rolling_mean_30',
    'rolling_std_7', 'rolling_std_14', 'rolling_std_30',
    'rolling_min_7', 'rolling_max_7',
    'price_ratio', 'effective_price', 'price_discount_interaction',
    'demand_volatility', 'sales_momentum', 'weekend_or_holiday'
]


# ============================================================================
# ✂️ CELL 7: TIME-BASED TRAIN-TEST SPLIT
# ============================================================================

max_date = df['date'].max()
split_date = max_date - pd.Timedelta(days=90)

train_df = df[df['date'] < split_date].copy()
test_df = df[df['date'] >= split_date].copy()

X_train = train_df[feature_cols]
y_train = train_df['sales']
X_test = test_df[feature_cols]
y_test = test_df['sales']

print("✂️ TIME-BASED TRAIN-TEST SPLIT")
print(f"   Split date: {split_date.date()}")
print(f"   Train: {len(train_df):,} rows | Test: {len(test_df):,} rows")
