"""Export a small CSV slice of the held-out test set for manual upload-and-test in the dashboard.
These rows were never used in training — genuinely unseen by the model."""

from pathlib import Path

import pandas as pd

DATA_DIR = Path("data/processed")
OUT_PATH = Path("demo_upload.csv")


def main():
    X_test = pd.read_parquet(DATA_DIR / "X_test.parquet")
    y_bin = pd.read_parquet(DATA_DIR / "ybin_test.parquet")["binary_label"]
    y_multi = pd.read_parquet(DATA_DIR / "ymulti_test.parquet")["multiclass_label"]

    benign = X_test[y_bin == 0].sample(100, random_state=7)
    attack = X_test[y_bin == 1].sample(100, random_state=7)
    demo = pd.concat([benign, attack]).sample(
        frac=1, random_state=7
    )  # shuffle so it's not grouped

    demo.to_csv(OUT_PATH, index=False)

    # Separate answer key, for YOU to check predictions against — never upload this one
    answer_key = pd.DataFrame(
        {
            "true_binary": y_bin.loc[demo.index],
            "true_attack_type": y_multi.loc[demo.index],
        }
    )
    answer_key.to_csv("demo_upload_answers.csv")

    print(f"Saved {OUT_PATH} ({len(demo)} rows: 100 benign + 100 attack, shuffled)")
    print(
        "Saved demo_upload_answers.csv — the ground truth, for YOU to compare against, don't upload this one"
    )


if __name__ == "__main__":
    main()
