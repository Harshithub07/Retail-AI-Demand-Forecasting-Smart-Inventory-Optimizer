# ============================================================================
# 🤖 CELL 8: MODEL TRAINING
# ============================================================================
# We train two models and compare them:
#   1. XGBoost Regressor — Primary model (gradient boosted trees, fast & accurate)
#   2. Random Forest Regressor — Baseline comparison

print("🤖 MODEL TRAINING")
print("=" * 60)

# ─── Model 1: XGBoost Regressor ───
print("\n🔹 Training XGBoost Regressor...")
xgb_model = xgb.XGBRegressor(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=5,
    reg_alpha=0.1,
    reg_lambda=1.0,
    random_state=42,
    n_jobs=-1,
    verbosity=0
)
xgb_model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
xgb_pred = xgb_model.predict(X_test)
print("   ✅ XGBoost trained!")

# ─── Model 2: Random Forest Regressor ───
print("\n🔹 Training Random Forest Regressor...")
rf_model = RandomForestRegressor(
    n_estimators=200,
    max_depth=12,
    min_samples_split=10,
    min_samples_leaf=5,
    random_state=42,
    n_jobs=-1
)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)
print("   ✅ Random Forest trained!")


# ============================================================================
# 📏 CELL 9: MODEL EVALUATION
# ============================================================================

def evaluate_model(y_true, y_pred, model_name):
    """Calculate and display evaluation metrics."""
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1))) * 100
    return {'Model': model_name, 'RMSE': round(rmse, 2), 'MAE': round(mae, 2),
            'R² Score': round(r2, 4), 'MAPE (%)': round(mape, 2)}

print("\n📏 MODEL EVALUATION")
print("=" * 60)

xgb_metrics = evaluate_model(y_test, xgb_pred, 'XGBoost')
rf_metrics = evaluate_model(y_test, rf_pred, 'Random Forest')

results_df = pd.DataFrame([xgb_metrics, rf_metrics])
print("\n" + results_df.to_string(index=False))

best_model_name = results_df.loc[results_df['RMSE'].idxmin(), 'Model']
print(f"\n🏆 Best Model: {best_model_name} (lowest RMSE)")

# Select best model and predictions
if best_model_name == 'XGBoost':
    best_model = xgb_model
    best_pred = xgb_pred
else:
    best_model = rf_model
    best_pred = rf_pred


# ============================================================================
# 📈 CELL 10: EVALUATION VISUALIZATIONS
# ============================================================================

# --- 1. Actual vs Predicted (scatter) ---
fig = make_subplots(rows=2, cols=2,
    subplot_titles=(
        'Actual vs Predicted (Scatter)',
        'Prediction Error Distribution',
        'Actual vs Predicted Over Time (Sample)',
        'Model Comparison'
    ))

# Scatter plot
sample_idx = np.random.choice(len(y_test), min(2000, len(y_test)), replace=False)
fig.add_trace(go.Scatter(
    x=y_test.values[sample_idx], y=best_pred[sample_idx],
    mode='markers', marker=dict(color='#8b5cf6', size=3, opacity=0.4),
    name='Predictions'
), row=1, col=1)
fig.add_trace(go.Scatter(
    x=[0, y_test.max()], y=[0, y_test.max()],
    mode='lines', line=dict(color='#ef4444', dash='dash', width=2),
    name='Perfect'
), row=1, col=1)

# Error distribution
errors = y_test.values - best_pred
fig.add_trace(go.Histogram(
    x=errors, nbinsx=60, marker_color='#6366f1', name='Errors'
), row=1, col=2)

# Time series comparison (sample: 1 store, 1 product)
sample = test_df[(test_df['store_id'] == 1) & (test_df['product_id'] == 1)].copy()
sample_pred = best_model.predict(sample[feature_cols])
fig.add_trace(go.Scatter(
    x=sample['date'], y=sample['sales'],
    mode='lines', line=dict(color='#22c55e', width=2), name='Actual'
), row=2, col=1)
fig.add_trace(go.Scatter(
    x=sample['date'], y=sample_pred,
    mode='lines', line=dict(color='#f59e0b', width=2, dash='dot'), name='Predicted'
), row=2, col=1)

# Model comparison bar chart
fig.add_trace(go.Bar(
    x=['RMSE', 'MAE'], y=[xgb_metrics['RMSE'], xgb_metrics['MAE']],
    name='XGBoost', marker_color='#6366f1'
), row=2, col=2)
fig.add_trace(go.Bar(
    x=['RMSE', 'MAE'], y=[rf_metrics['RMSE'], rf_metrics['MAE']],
    name='Random Forest', marker_color='#a78bfa'
), row=2, col=2)

fig.update_layout(height=800, title_text="📊 Model Evaluation Dashboard",
    template='plotly_dark', showlegend=True)
fig.show()


# ============================================================================
# 🔍 CELL 11: FEATURE IMPORTANCE & EXPLAINABILITY
# ============================================================================

print("⭐ FEATURE IMPORTANCE & EXPLAINABILITY")
print("=" * 60)

# Get feature importances from XGBoost
importances = best_model.feature_importances_ if hasattr(best_model, 'feature_importances_') else xgb_model.feature_importances_
feat_imp_df = pd.DataFrame({
    'Feature': feature_cols,
    'Importance': importances
}).sort_values('Importance', ascending=True)

# Plot
fig = go.Figure(go.Bar(
    x=feat_imp_df['Importance'],
    y=feat_imp_df['Feature'],
    orientation='h',
    marker=dict(
        color=feat_imp_df['Importance'],
        colorscale='Viridis',
        showscale=True,
        colorbar=dict(title='Importance')
    )
))
fig.update_layout(
    title='🧠 Feature Importance (XGBoost)',
    xaxis_title='Importance Score',
    yaxis_title='Feature',
    height=800,
    template='plotly_dark',
    margin=dict(l=200)
)
fig.show()

# Top 3 factors
print("\n🔝 TOP 3 MOST IMPORTANT FEATURES:")
top3 = feat_imp_df.nlargest(3, 'Importance')
for i, (_, row) in enumerate(top3.iterrows(), 1):
    explanations = {
        'sales_lag_1': "Yesterday's sales are the strongest predictor — demand has strong day-to-day momentum.",
        'rolling_mean_7': "The 7-day average captures weekly trends, smoothing out daily noise.",
        'sales_lag_7': "Same-day-last-week sales capture weekly seasonality (e.g., Monday patterns).",
        'rolling_mean_30': "Monthly average shows broader demand trends.",
        'price': "Price directly affects purchase decisions — higher price reduces demand.",
        'day_of_week': "Certain days consistently have higher/lower sales.",
        'rolling_mean_14': "Two-week trend helps predict medium-term demand shifts.",
    }
    explanation = explanations.get(row['Feature'], "This feature captures important demand patterns.")
    print(f"\n   {i}. {row['Feature']} (score: {row['Importance']:.4f})")
    print(f"      → {explanation}")


# ============================================================================
# 📦 CELL 12: INVENTORY OPTIMIZATION
# ============================================================================
# After predicting demand, we calculate optimal stock levels.

print("\n📦 INVENTORY OPTIMIZATION")
print("=" * 60)

def calculate_inventory(predicted_demand, safety_buffer=0.15):
    """
    Calculate inventory recommendations.

    Formulas:
    - Recommended Stock = Predicted Demand × (1 + Safety Buffer)
    - Stockout Risk:
        HIGH   if demand_volatility > 0.3 (unpredictable demand)
        MEDIUM if demand_volatility > 0.15
        LOW    otherwise
    - Overstock Risk:
        HIGH   if recommended_stock > 1.5 × avg_demand
        MEDIUM if recommended_stock > 1.25 × avg_demand
        LOW    otherwise
    """
    results = test_df.copy()
    results['predicted_demand'] = predicted_demand
    results['recommended_stock'] = np.ceil(predicted_demand * (1 + safety_buffer)).astype(int)
    results['safety_stock'] = np.ceil(predicted_demand * safety_buffer).astype(int)

    # Stockout risk based on demand volatility
    results['stockout_risk'] = results['demand_volatility'].apply(
        lambda v: 'HIGH' if v > 0.3 else ('MEDIUM' if v > 0.15 else 'LOW')
    )

    # Overstock risk
    avg_demand = results.groupby(['store_id', 'product_id'])['predicted_demand'].transform('mean')
    results['overstock_ratio'] = results['recommended_stock'] / (avg_demand + 1)
    results['overstock_risk'] = results['overstock_ratio'].apply(
        lambda r: 'HIGH' if r > 1.5 else ('MEDIUM' if r > 1.25 else 'LOW')
    )

    return results

inventory_df = calculate_inventory(best_pred, safety_buffer=0.15)

# Display sample
sample_inv = inventory_df[
    (inventory_df['store_id'] == 1) & (inventory_df['product_id'] == 1)
][['date', 'product_name', 'sales', 'predicted_demand', 'recommended_stock',
   'safety_stock', 'stockout_risk', 'overstock_risk']].head(10)

print("\n📋 Sample Inventory Recommendations (Store 1, Milk):")
print(sample_inv.to_string(index=False))

# Risk summary
print("\n⚠️ RISK DISTRIBUTION:")
print(f"\n   Stockout Risk:")
print(inventory_df['stockout_risk'].value_counts().to_string())
print(f"\n   Overstock Risk:")
print(inventory_df['overstock_risk'].value_counts().to_string())

# Visualization
risk_data = inventory_df['stockout_risk'].value_counts()
fig = make_subplots(rows=1, cols=2,
    specs=[[{'type': 'pie'}, {'type': 'pie'}]],
    subplot_titles=('Stockout Risk Distribution', 'Overstock Risk Distribution'))

colors = {'LOW': '#22c55e', 'MEDIUM': '#f59e0b', 'HIGH': '#ef4444'}
fig.add_trace(go.Pie(
    labels=risk_data.index, values=risk_data.values,
    marker=dict(colors=[colors.get(r, '#888') for r in risk_data.index]),
    textinfo='percent+label'
), row=1, col=1)

overstock_data = inventory_df['overstock_risk'].value_counts()
fig.add_trace(go.Pie(
    labels=overstock_data.index, values=overstock_data.values,
    marker=dict(colors=[colors.get(r, '#888') for r in overstock_data.index]),
    textinfo='percent+label'
), row=1, col=2)

fig.update_layout(title_text="📦 Inventory Risk Analysis", template='plotly_dark', height=400)
fig.show()


# ============================================================================
# 🧪 CELL 13: WHAT-IF ANALYSIS
# ============================================================================
# Simulate how demand changes when business conditions change.

print("\n🧪 WHAT-IF ANALYSIS")
print("=" * 60)

def what_if_analysis(base_row, model, feature_cols,
                     price_change_pct=0, discount=None, holiday=None):
    """
    Simulate demand under different conditions.
    - price_change_pct: e.g., +10 means 10% price increase
    - discount: override discount (0 to 0.5)
    - holiday: override holiday flag (0 or 1)
    """
    modified = base_row.copy()

    if price_change_pct != 0:
        modified['price'] = modified['price'] * (1 + price_change_pct / 100)
        modified['effective_price'] = modified['price'] * (1 - modified['discount'])
        modified['price_discount_interaction'] = modified['price'] * modified['discount']

    if discount is not None:
        modified['discount'] = discount
        modified['effective_price'] = modified['price'] * (1 - discount)
        modified['price_discount_interaction'] = modified['price'] * discount

    if holiday is not None:
        modified['is_holiday'] = holiday
        modified['weekend_or_holiday'] = max(modified['is_weekend'], holiday)

    prediction = model.predict(modified[feature_cols].values.reshape(1, -1))[0]
    return max(0, prediction)


# Pick a sample row for simulation
base = test_df[(test_df['store_id'] == 1) & (test_df['product_id'] == 1)].iloc[15]
base_demand = best_model.predict(base[feature_cols].values.reshape(1, -1))[0]

print(f"\n📍 Base scenario: Store 1, Product: {base['product_name']}, Date: {base['date'].date()}")
print(f"   Base predicted demand: {base_demand:.0f} units")

# Scenario 1: Price changes
print("\n── Scenario 1: Price Changes ──")
price_changes = [-20, -10, 0, 10, 20, 30]
price_results = []
for pct in price_changes:
    demand = what_if_analysis(base, best_model, feature_cols, price_change_pct=pct)
    change = ((demand - base_demand) / base_demand) * 100
    price_results.append({'Price Change (%)': pct, 'Predicted Demand': round(demand),
                          'Demand Change (%)': round(change, 1)})
    print(f"   Price {pct:+d}% → Demand: {demand:.0f} ({change:+.1f}%)")

# Scenario 2: Discount changes
print("\n── Scenario 2: Discount Changes ──")
discounts = [0.0, 0.05, 0.10, 0.15, 0.20, 0.30]
discount_results = []
for disc in discounts:
    demand = what_if_analysis(base, best_model, feature_cols, discount=disc)
    change = ((demand - base_demand) / base_demand) * 100
    discount_results.append({'Discount': f"{disc*100:.0f}%", 'Predicted Demand': round(demand),
                             'Demand Change (%)': round(change, 1)})
    print(f"   Discount {disc*100:.0f}% → Demand: {demand:.0f} ({change:+.1f}%)")

# Scenario 3: Holiday effect
print("\n── Scenario 3: Holiday Effect ──")
normal = what_if_analysis(base, best_model, feature_cols, holiday=0)
holiday = what_if_analysis(base, best_model, feature_cols, holiday=1)
print(f"   Normal day:  {normal:.0f} units")
print(f"   Holiday:     {holiday:.0f} units ({((holiday-normal)/normal)*100:+.1f}%)")

# What-If Visualization
fig = make_subplots(rows=1, cols=2,
    subplot_titles=('Impact of Price Changes', 'Impact of Discounts'))

pr_df = pd.DataFrame(price_results)
fig.add_trace(go.Bar(
    x=pr_df['Price Change (%)'].astype(str) + '%',
    y=pr_df['Predicted Demand'],
    marker_color=['#22c55e' if x <= 0 else '#ef4444' for x in pr_df['Price Change (%)']],
    name='Price Impact'
), row=1, col=1)

dr_df = pd.DataFrame(discount_results)
fig.add_trace(go.Bar(
    x=dr_df['Discount'],
    y=dr_df['Predicted Demand'],
    marker_color='#6366f1',
    name='Discount Impact'
), row=1, col=2)

fig.update_layout(title_text="🧪 What-If Analysis Results", template='plotly_dark',
                  height=450, showlegend=False)
fig.show()


# ============================================================================
# 🔮 CELL 14: INTERACTIVE PREDICTION SYSTEM
# ============================================================================
# A function to predict demand for any store/product/date combination.

def predict_demand(store_id, product_id, date_str, price=None, discount=0.0,
                   promotion=0, is_holiday=0, model=None, data=None, feature_cols=None):
    """
    Predict demand for a given store, product, and date.
    Returns: predicted demand, recommended stock, risk level, explanation.
    """
    if model is None:
        model = best_model
    if data is None:
        data = df
    if feature_cols is None:
        feature_cols_local = feature_cols

    date = pd.Timestamp(date_str)

    # Get historical data for this store-product
    hist = data[(data['store_id'] == store_id) & (data['product_id'] == product_id)].copy()
    hist = hist.sort_values('date')

    if len(hist) == 0:
        return "No historical data for this store-product combination."

    # Use the last available row as template for lag/rolling features
    last_row = hist.iloc[-1].copy()

    # Update with new values
    last_row['date'] = date
    last_row['day'] = date.day
    last_row['month'] = date.month
    last_row['year'] = date.year
    last_row['day_of_week'] = date.dayofweek
    last_row['week_of_year'] = date.isocalendar().week
    last_row['quarter'] = date.quarter
    last_row['is_weekend'] = 1 if date.dayofweek >= 5 else 0
    last_row['is_month_start'] = 1 if date.day == 1 else 0
    last_row['is_month_end'] = 1 if date.day >= 28 else 0
    last_row['season'] = {12:1,1:1,2:1,3:2,4:2,5:2,6:3,7:3,8:3,9:4,10:4,11:4}[date.month]
    last_row['day_of_year'] = date.dayofyear
    last_row['is_holiday'] = is_holiday
    last_row['promotion'] = promotion
    last_row['weekend_or_holiday'] = max(last_row['is_weekend'], is_holiday)

    if price is not None:
        last_row['price'] = price
    last_row['discount'] = discount
    last_row['effective_price'] = last_row['price'] * (1 - discount)
    last_row['price_discount_interaction'] = last_row['price'] * discount

    # Predict
    features = last_row[feature_cols].values.reshape(1, -1)
    predicted = max(0, model.predict(features)[0])

    # Inventory calculations
    safety_buffer = 0.15
    recommended_stock = int(np.ceil(predicted * (1 + safety_buffer)))
    safety_stock = int(np.ceil(predicted * safety_buffer))

    # Risk
    vol = last_row.get('demand_volatility', 0)
    if vol > 0.3:
        risk = '🔴 HIGH'
    elif vol > 0.15:
        risk = '🟡 MEDIUM'
    else:
        risk = '🟢 LOW'

    # Top factors
    importances_dict = dict(zip(feature_cols, best_model.feature_importances_))
    top_features = sorted(importances_dict.items(), key=lambda x: x[1], reverse=True)[:3]

    print("=" * 60)
    print(f"🎯 DEMAND PREDICTION REPORT")
    print("=" * 60)
    print(f"   Store: {store_id} | Product: {last_row.get('product_name', product_id)}")
    print(f"   Date: {date_str} | Price: ${last_row['price']:.2f} | Discount: {discount*100:.0f}%")
    print(f"\n   📈 Predicted Demand:     {predicted:.0f} units")
    print(f"   📦 Recommended Stock:    {recommended_stock} units")
    print(f"   🛡️ Safety Stock:         {safety_stock} units")
    print(f"   ⚠️ Stockout Risk:        {risk}")
    print(f"\n   🧠 Top 3 Prediction Factors:")
    for feat, imp in top_features:
        print(f"      • {feat}: {imp:.4f}")
    print("=" * 60)

    return {
        'predicted_demand': round(predicted),
        'recommended_stock': recommended_stock,
        'safety_stock': safety_stock,
        'risk_level': risk
    }

# Example predictions
print("\n🎯 EXAMPLE PREDICTIONS")
print("-" * 60)
predict_demand(1, 1, '2024-01-15', feature_cols=feature_cols)
print()
predict_demand(2, 4, '2024-01-20', discount=0.20, is_holiday=1, feature_cols=feature_cols)


# ============================================================================
# 💾 CELL 14: SAVE MODEL & RESULTS
# ============================================================================

# Save model
os.makedirs('models', exist_ok=True)
joblib.dump(best_model, 'models/best_model.joblib')
joblib.dump(xgb_model, 'models/xgboost_model.joblib')
joblib.dump(rf_model, 'models/random_forest_model.joblib')
print("💾 Models saved to /models/ directory")

# Save feature list
joblib.dump(feature_cols, 'models/feature_cols.joblib')

# Save results
os.makedirs('data', exist_ok=True)
inventory_df[['date', 'store_id', 'product_id', 'product_name', 'sales',
              'predicted_demand', 'recommended_stock', 'safety_stock',
              'stockout_risk', 'overstock_risk']].to_csv('data/predictions.csv', index=False)
print("💾 Predictions saved to data/predictions.csv")

# Save dataset
df.to_csv('data/retail_dataset_with_features.csv', index=False)
print("💾 Full dataset saved to data/retail_dataset_with_features.csv")

# Save metrics
with open('models/evaluation_metrics.txt', 'w') as f:
    f.write("MODEL EVALUATION METRICS\n")
    f.write("=" * 40 + "\n\n")
    f.write(results_df.to_string(index=False))
    f.write(f"\n\nBest Model: {best_model_name}\n")
print("💾 Metrics saved to models/evaluation_metrics.txt")

print("\n✅ ALL FILES SAVED SUCCESSFULLY!")
print(f"\n📁 Project Structure:")
print(f"   📂 models/")
print(f"      ├── best_model.joblib")
print(f"      ├── xgboost_model.joblib")
print(f"      ├── random_forest_model.joblib")
print(f"      ├── feature_cols.joblib")
print(f"      └── evaluation_metrics.txt")
print(f"   📂 data/")
print(f"      ├── retail_dataset_with_features.csv")
print(f"      └── predictions.csv")


# ============================================================================
# 📊 CELL 15: FINAL SUMMARY DASHBOARD
# ============================================================================

print("\n" + "=" * 60)
print("📊 FINAL PROJECT SUMMARY")
print("=" * 60)

print(f"""
┌─────────────────────────────────────────────────────────┐
│  Retail Demand Forecasting & Inventory Optimization     │
├─────────────────────────────────────────────────────────┤
│                                                         │
│  📊 Dataset:    {df.shape[0]:,} rows × {df.shape[1]} columns            │
│  🏪 Stores:     {df['store_id'].nunique()} stores                              │
│  📦 Products:   {df['product_id'].nunique()} products                            │
│  📅 Date Range: {df['date'].min().date()} to {df['date'].max().date()}      │
│                                                         │
│  ⭐ Features:   {len(feature_cols)} engineered features                 │
│  🤖 Best Model: {best_model_name:<20}                   │
│                                                         │
│  📏 Metrics:                                            │
│     RMSE:  {xgb_metrics['RMSE']:<10}                                │
│     MAE:   {xgb_metrics['MAE']:<10}                                │
│     R²:    {xgb_metrics['R² Score']:<10}                                │
│                                                         │
│  ✅ Inventory optimization: ACTIVE                      │
│  ✅ What-if analysis:       ACTIVE                      │
│  ✅ Explainability:         ACTIVE                      │
│                                                         │
└─────────────────────────────────────────────────────────┘
""")

print("🎉 Project complete! Ready for viva presentation.")
