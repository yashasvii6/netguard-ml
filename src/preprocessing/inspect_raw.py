from pathlib import Path
from collections import Counter
import pandas as pd

RAW_DIR = Path("data/raw")

def main() -> None:
    files = sorted(RAW_DIR.glob("*.csv"))
    if not files:
        print(f"No CSV files found in {RAW_DIR.resolve()}")
        return

    total_rows = 0
    total_labels = Counter()
    reference_columns = None
    columns_match = True

    for f in files:
        # latin-1 because some label text contains non-UTF-8 characters
        df = pd.read_csv(f, encoding="latin-1", low_memory=False)
        # Column names in this dataset often start with a space, e.g. ' Label'
        df.columns = df.columns.str.strip()

        if reference_columns is None:
            reference_columns = list(df.columns)
        elif list(df.columns) != reference_columns:
            columns_match = False
            print(f"WARNING: column mismatch in {f.name}")

        counts = df["Label"].value_counts()
        total_rows += len(df)
        total_labels.update(counts.to_dict())

        print(f"\n{f.name}")
        print(f"  rows={len(df):,} columns={df.shape[1]}")
        print("  labels:", dict(counts))

    print("\n" + "=" * 60)
    print(f"FILES: {len(files)}")
    print(f"TOTAL ROWS: {total_rows:,}")
    print(f"ALL FILES SAME COLUMNS: {columns_match}")
    print("\nOVERALL LABEL COUNTS:")
    for label, n in total_labels.most_common():
        print(f"  {label:<35} {n:>10,} ({n / total_rows:.3%})")

if __name__ == "__main__":
    main()
