# ============================================================================
# 📥 CELL 15: PACKAGE & DOWNLOAD FOR LOCAL USE
# ============================================================================
# This cell zips all model files and data so you can download them
# and use them in the local Flask dashboard.

import shutil

# Create export directory
os.makedirs('export/models', exist_ok=True)
os.makedirs('export/data', exist_ok=True)

# Copy models
for f in ['best_model.joblib', 'xgboost_model.joblib', 'random_forest_model.joblib',
          'feature_cols.joblib', 'evaluation_metrics.txt']:
    shutil.copy(f'models/{f}', f'export/models/{f}')

# Copy data files
shutil.copy('data/predictions.csv', 'export/data/predictions.csv')
shutil.copy('data/retail_dataset_with_features.csv', 'export/data/retail_dataset_with_features.csv')

# Also save evaluation metrics as JSON for the web dashboard
import json

metrics_export = {
    'xgboost': xgb_metrics,
    'random_forest': rf_metrics,
    'best_model': best_model_name,
    'feature_cols': feature_cols,
    'feature_importances': dict(zip(feature_cols, xgb_model.feature_importances_.tolist())),
    'dataset_info': {
        'total_rows': int(df.shape[0]),
        'total_features': int(df.shape[1]),
        'stores': int(df['store_id'].nunique()),
        'products': int(df['product_id'].nunique()),
        'date_min': str(df['date'].min().date()),
        'date_max': str(df['date'].max().date()),
    },
    'product_names': dict(zip(
        df.groupby('product_id')['product_name'].first().index.tolist(),
        df.groupby('product_id')['product_name'].first().values.tolist()
    )),
    'categories': dict(zip(
        df.groupby('product_id')['category'].first().index.tolist(),
        df.groupby('product_id')['category'].first().values.tolist()
    ))
}
with open('export/data/metrics.json', 'w') as f:
    json.dump(metrics_export, f, indent=2)

# Save a smaller dataset for the dashboard (last 90 days)
dashboard_data = df[df['date'] >= (df['date'].max() - pd.Timedelta(days=90))].copy()
dashboard_data['date'] = dashboard_data['date'].dt.strftime('%Y-%m-%d')
dashboard_data.to_csv('export/data/dashboard_data.csv', index=False)

# Zip everything
shutil.make_archive('retail_forecasting_export', 'zip', 'export')
print("✅ Export package created: retail_forecasting_export.zip")

# Download in Colab
try:
    from google.colab import files
    files.download('retail_forecasting_export.zip')
    print("📥 Download started! Save this zip to your project folder.")
except ImportError:
    print("📁 Not running in Colab. Find the zip at: retail_forecasting_export.zip")

print("""
╔══════════════════════════════════════════════════════════╗
║  📋 NEXT STEPS (LOCAL MACHINE)                          ║
╠══════════════════════════════════════════════════════════╣
║                                                          ║
║  1. Extract retail_forecasting_export.zip                ║
║  2. Copy 'models/' and 'data/' folders into your         ║
║     project directory                                    ║
║  3. Run: pip install flask pandas numpy xgboost joblib    ║
║  4. Run: python app.py                                   ║
║  5. Open: http://localhost:5000                           ║
║                                                          ║
╚══════════════════════════════════════════════════════════╝
""")
