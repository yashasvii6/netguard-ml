"""Step B: scale features for the autoencoder.
log1p tames heavy-tailed values, then StandardScaler centres them.
The scaler learns from TRAIN only, so nothing leaks from the test days.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

SPLIT_DIR = Path("data/processed/day_split")
MODEL_DIR = Path("models")
NON_FEATURES = ["Label", "source_day"]

train = pd.read_parquet(SPLIT_DIR / "train.parquet")
features = [c for c in train.columns if c not in NON_FEATURES]

# a few columns (like Init_Win_bytes) can be negative, so shift before log1p
mins = train[features].min().clip(upper=0)


def transform(df):
    x = df[features].to_numpy(dtype="float64") - mins.to_numpy()
    return np.log1p(np.clip(x, 0, None))


scaler = StandardScaler().fit(transform(train))

for name in ["train", "val", "test"]:
    df = pd.read_parquet(SPLIT_DIR / f"{name}.parquet")
    x = scaler.transform(transform(df)).astype("float32")
    np.save(SPLIT_DIR / f"{name}_x.npy", x)
    df[["Label", "source_day"]].to_parquet(
        SPLIT_DIR / f"{name}_meta.parquet", index=False
    )
    print(f"{name}: {x.shape}, mean {x.mean():.3f}, max {x.max():.1f}")

MODEL_DIR.mkdir(exist_ok=True)
joblib.dump(
    {"scaler": scaler, "mins": mins, "features": features},
    MODEL_DIR / "ae_scaler.joblib",
)
print("features:", len(features))
