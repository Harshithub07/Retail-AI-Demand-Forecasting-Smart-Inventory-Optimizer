import joblib
import os
MODEL_DIR = 'models'
feature_cols = joblib.load(os.path.join(MODEL_DIR, 'feature_cols.joblib'))
print(feature_cols)
