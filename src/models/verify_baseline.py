"""Step 5c: Verify the baseline isn't too good to be true — cross-validation + train/test overlap check."""

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

X_train = pd.read_parquet("data/processed/X_train.parquet")
X_test = pd.read_parquet("data/processed/X_test.parquet")
y_train = pd.read_parquet("data/processed/ybin_train.parquet")["binary_label"]

# --- Check 1: exact row overlap between train and test (post-split) ---
train_hashes = pd.util.hash_pandas_object(X_train, index=False)
test_hashes = pd.util.hash_pandas_object(X_test, index=False)
overlap = set(train_hashes) & set(test_hashes)
print(
    f"Exact-duplicate feature rows shared between train and test: {len(overlap):,} "
    f"({len(overlap) / len(X_test):.3%} of test set)"
)

# --- Check 2: 5-fold cross-validation on TRAIN only (small model for speed) ---
rf = RandomForestClassifier(
    n_estimators=50, max_depth=20, class_weight="balanced", n_jobs=-1, random_state=42
)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(rf, X_train, y_train, cv=cv, scoring="f1", n_jobs=-1)
print(f"\n5-fold CV F1 scores: {[round(s, 4) for s in scores]}")
print(f"Mean: {scores.mean():.4f}  |  Std: {scores.std():.4f}")
