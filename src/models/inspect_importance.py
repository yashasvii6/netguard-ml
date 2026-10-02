"""Step 5b: Inspect Random Forest feature importances to check for suspicious leakage."""

import joblib
import pandas as pd

X_train = pd.read_parquet("data/processed/X_train.parquet")
rf = joblib.load("models/rf_baseline.joblib")

importances = pd.Series(rf.feature_importances_, index=X_train.columns).sort_values(
    ascending=False
)
print("TOP 15 FEATURES BY IMPORTANCE:")
print(importances.head(15).to_string())

print(f"\nTop feature alone accounts for {importances.iloc[0]:.1%} of total importance")
print(
    f"Top 3 features account for {importances.iloc[:3].sum():.1%} of total importance"
)
