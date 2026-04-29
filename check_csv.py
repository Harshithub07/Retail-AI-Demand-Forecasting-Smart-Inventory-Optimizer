import pandas as pd
df = pd.read_csv('data/dashboard_data.csv')
print("Data Types:")
print(df.dtypes[['store_id', 'product_id']])
print("\nFirst 5 rows:")
print(df[['store_id', 'product_id']].head())
print("\nUnique Store IDs:", df['store_id'].unique())
print("Unique Product IDs:", df['product_id'].unique())
