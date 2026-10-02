"""Step 4: Encode labels and create a stratified, leak-safe train/test split."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

IN_PATH = Path("data/processed/cicids2017_clean.parquet")
OUT_DIR = Path("data/processed")

DROP_COLS = [
    "source_day"
]  # never a model feature: leaks which day/attack-campaign a flow is from


def main() -> None:
    df = pd.read_parquet(IN_PATH)

    df["binary_label"] = (df["Label"] != "BENIGN").astype(int)  # 0=BENIGN, 1=ATTACK
    df["multiclass_label"] = df["Label"]

    feature_cols = [
        c
        for c in df.columns
        if c not in DROP_COLS + ["Label", "binary_label", "multiclass_label"]
    ]

    X = df[feature_cols]
    y_bin = df["binary_label"]
    y_multi = df["multiclass_label"]

    X_train, X_test, ybin_train, ybin_test, ymulti_train, ymulti_test = (
        train_test_split(
            X,
            y_bin,
            y_multi,
            test_size=0.2,
            random_state=42,
            stratify=y_multi,
        )
    )

    print(f"Train: {len(X_train):,} rows | Test: {len(X_test):,} rows")
    print(f"Features used: {len(feature_cols)}")
    print("\nTrain binary label balance:")
    print(ybin_train.value_counts(normalize=True).round(4).to_string())
    print(
        "\nAny multiclass label missing from TEST set?",
        set(ymulti_train.unique()) - set(ymulti_test.unique()) or "None",
    )

    X_train.to_parquet(OUT_DIR / "X_train.parquet", index=False)
    X_test.to_parquet(OUT_DIR / "X_test.parquet", index=False)
    ybin_train.to_frame().to_parquet(OUT_DIR / "ybin_train.parquet", index=False)
    ybin_test.to_frame().to_parquet(OUT_DIR / "ybin_test.parquet", index=False)
    ymulti_train.to_frame().to_parquet(OUT_DIR / "ymulti_train.parquet", index=False)
    ymulti_test.to_frame().to_parquet(OUT_DIR / "ymulti_test.parquet", index=False)
    print("\nSaved 6 files to data/processed/")


if __name__ == "__main__":
    main()
