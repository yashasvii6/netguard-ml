"""Step A: split CIC-IDS2017 by capture day for the autoencoder.
Train on normal Monday traffic only; test on Tuesday to Friday.
"""

from pathlib import Path

import pandas as pd

IN_PATH = Path("data/processed/cicids2017_clean.parquet")
OUT_DIR = Path("data/processed/day_split")

df = pd.read_parquet(IN_PATH)

monday = df[df["source_day"] == "Monday"]
test = df[df["source_day"] != "Monday"]

train = monday.sample(frac=0.8, random_state=42)
val = monday.drop(train.index)

OUT_DIR.mkdir(parents=True, exist_ok=True)
train.to_parquet(OUT_DIR / "train.parquet", index=False)
val.to_parquet(OUT_DIR / "val.parquet", index=False)
test.to_parquet(OUT_DIR / "test.parquet", index=False)

print(f"train (Monday 80%): {len(train):,}")
print(f"val   (Monday 20%): {len(val):,}")
print(f"test  (Tue-Fri)   : {len(test):,}")
print(test["Label"].value_counts().to_string())
