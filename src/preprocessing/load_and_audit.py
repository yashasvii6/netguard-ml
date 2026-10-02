"""Step 2: Load all raw CSVs, fix labels, save Parquet, audit data quality."""
from pathlib import Path

import numpy as np
import pandas as pd

RAW_DIR = Path("data/raw")
OUT_PATH = Path("data/processed/cicids2017_all.parquet")


def load_all() -> pd.DataFrame:
    frames = []
    for f in sorted(RAW_DIR.glob("*.csv")):
        df = pd.read_csv(f, encoding="latin-1", low_memory=False)
        df.columns = df.columns.str.strip()
        # Fix garbled characters in labels: 'Web Attack ï¿½ XSS' -> 'Web Attack - XSS'
        df["Label"] = df["Label"].astype(str).str.strip()
        df["Label"] = df["Label"].str.replace(r"[^\x20-\x7E]+", "-", regex=True)
        # Which day of the week the flow came from (useful for time-based splits later)
        df["source_day"] = f.name.split("-")[0]
        # Force all features to numeric float32 to save memory
        feature_cols = [c for c in df.columns if c not in ("Label", "source_day")]
        for c in feature_cols:
            df[c] = pd.to_numeric(df[c], errors="coerce").astype("float32")
        frames.append(df)
        print(f"loaded {f.name}: {len(df):,} rows")
    return pd.concat(frames, ignore_index=True)


def audit(df: pd.DataFrame) -> None:
    feature_cols = [c for c in df.columns if c not in ("Label", "source_day")]
    print("\n" + "=" * 60)
    print(f"SHAPE: {df.shape}  | memory: {df.memory_usage(deep=True).sum() / 1e9:.2f} GB")

    print("\nCLEANED LABELS:")
    print(df["Label"].value_counts().to_string())

    # 1) Infinity / NaN values
    print("\nCOLUMNS WITH INFINITY OR NaN:")
    found = False
    for c in feature_cols:
        n_inf = int(np.isinf(df[c]).sum())
        n_nan = int(df[c].isna().sum())
        if n_inf or n_nan:
            found = True
            print(f"  {c:<25} inf={n_inf:>7,}  nan={n_nan:>7,}")
    if not found:
        print("  none")
    bad_rows = df[feature_cols].replace([np.inf, -np.inf], np.nan).isna().any(axis=1)
    print(f"ROWS WITH >=1 inf/NaN: {bad_rows.sum():,} ({bad_rows.mean():.3%})")
    print("Labels of those rows:")
    print(df.loc[bad_rows, "Label"].value_counts().to_string())

    # 2) Duplicate rows (same features and label)
    dup = df.duplicated(subset=feature_cols + ["Label"], keep="first")
    print(f"\nDUPLICATE ROWS: {dup.sum():,} ({dup.mean():.3%})")
    print("Duplicates per label (count, % of that label):")
    per_label = pd.DataFrame({
        "dups": df.loc[dup, "Label"].value_counts(),
        "total": df["Label"].value_counts(),
    }).fillna(0)
    per_label["pct"] = (per_label["dups"] / per_label["total"] * 100).round(1)
    print(per_label.astype({"dups": int, "total": int}).to_string())

    # 3) Constant columns (same value in every row: useless to a model)
    const = [c for c in feature_cols if df[c].nunique(dropna=True) <= 1]
    print(f"\nCONSTANT COLUMNS ({len(const)}): {const}")

    # 4) Duplicated columns (checked on a 200k-row sample for speed)
    sample = df[feature_cols].sample(200_000, random_state=42)
    dup_cols = sample.T.duplicated(keep="first")
    print(f"\nDUPLICATED COLUMNS (identical to an earlier column): "
          f"{list(dup_cols[dup_cols].index)}")

    # 5) Negative values where negatives look odd
    neg = [(c, float(df[c].min()), int((df[c] < 0).sum())) for c in feature_cols if df[c].min() < 0]
    print(f"\nCOLUMNS WITH NEGATIVE VALUES ({len(neg)}):")
    for c, mn, cnt in neg:
        print(f"  {c:<28} min={mn:>14,.0f}  rows<0={cnt:>8,}")


def main() -> None:
    df = load_all()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT_PATH, index=False)
    print(f"\nSaved {OUT_PATH}")
    audit(df)


if __name__ == "__main__":
    main()
