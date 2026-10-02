"""Step 3: Clean CIC-IDS2017. Order matters:
1) inf/NaN rows  2) impossible-negative rows  3) constant columns
4) duplicated columns  5) duplicate rows.
Every removal is logged to reports/cleaning_report.txt.
"""
from pathlib import Path

import numpy as np
import pandas as pd

IN_PATH = Path("data/processed/cicids2017_all.parquet")
OUT_PATH = Path("data/processed/cicids2017_clean.parquet")
REPORT_PATH = Path("reports/cleaning_report.txt")

NON_FEATURES = ["Label", "source_day"]
NEGATIVE_OK = ["Init_Win_bytes_forward", "Init_Win_bytes_backward"]

lines = []


def log(msg: str = "") -> None:
    print(msg)
    lines.append(str(msg))


def main() -> None:
    df = pd.read_parquet(IN_PATH)
    original_counts = df["Label"].value_counts()
    features = [c for c in df.columns if c not in NON_FEATURES]
    log(f"START: {len(df):,} rows, {len(features)} features")

    bad = np.zeros(len(df), dtype=bool)
    for c in features:
        bad |= ~np.isfinite(df[c].to_numpy())
    log(f"\n[1] Rows with inf/NaN removed: {bad.sum():,}")
    if bad.sum():
        log(df.loc[bad, "Label"].value_counts().to_string())
    df = df.loc[~bad].reset_index(drop=True)

    neg = np.zeros(len(df), dtype=bool)
    for c in features:
        if c not in NEGATIVE_OK:
            neg |= df[c].to_numpy() < 0
    log(f"\n[2] Rows with impossible negatives removed: {neg.sum():,}")
    if neg.sum():
        log(df.loc[neg, "Label"].value_counts().to_string())
    df = df.loc[~neg].reset_index(drop=True)

    const = [c for c in features if df[c].nunique() <= 1]
    log(f"\n[3] Constant columns dropped ({len(const)}):")
    for c in const:
        log(f"  Column: {c} | Reason: same value in every row | ML: no information to learn from")
    df = df.drop(columns=const)
    features = [c for c in features if c not in const]

    seen, dup_pairs = {}, []
    for c in features:
        h = int(pd.util.hash_pandas_object(df[c], index=False).sum())
        arr = df[c].to_numpy()
        match = next((o for o in seen.get(h, []) if np.array_equal(arr, df[o].to_numpy())), None)
        if match:
            dup_pairs.append((c, match))
        else:
            seen.setdefault(h, []).append(c)
    log(f"\n[4] Duplicated columns dropped ({len(dup_pairs)}):")
    for c, o in dup_pairs:
        log(f"  Column: {c} | Reason: identical to '{o}' | ML: redundant, distorts importance scores")
    df = df.drop(columns=[c for c, _ in dup_pairs])
    features = [c for c in features if c not in {c for c, _ in dup_pairs}]

    dup_full = df.duplicated(subset=features + ["Label"])
    dup_feat = df.duplicated(subset=features)
    log(f"\n[5] Duplicate rows removed: {dup_full.sum():,}")
    log(f"    (rows identical in features but with a DIFFERENT label, info only: "
        f"{dup_feat.sum() - dup_full.sum():,})")
    df = df.loc[~dup_full].reset_index(drop=True)

    final = df["Label"].value_counts()
    table = pd.DataFrame({"before": original_counts, "after": final}).fillna(0).astype(int)
    table["removed"] = table["before"] - table["after"]
    table["kept_%"] = (table["after"] / table["before"] * 100).round(1)
    log("\nPER-CLASS SUMMARY:")
    log(table.sort_values("before", ascending=False).to_string())

    log(f"\nFINAL: {len(df):,} rows, {len(features)} features")
    log(f"BENIGN share after cleaning: {(df['Label'] == 'BENIGN').mean():.2%}")

    df.to_parquet(OUT_PATH, index=False)
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    log(f"\nSaved {OUT_PATH} and {REPORT_PATH}")


if __name__ == "__main__":
    main()
