"""Step 6: Train and evaluate a multiclass model (attack-type classification)."""

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score

DATA_DIR = Path("data/processed")
MODELS_DIR = Path("models")
REPORTS_DIR = Path("reports")


def main():
    X_train = pd.read_parquet(DATA_DIR / "X_train.parquet")
    X_test = pd.read_parquet(DATA_DIR / "X_test.parquet")
    y_train = pd.read_parquet(DATA_DIR / "ymulti_train.parquet")["multiclass_label"]
    y_test = pd.read_parquet(DATA_DIR / "ymulti_test.parquet")["multiclass_label"]

    print("Train class counts:")
    print(y_train.value_counts().to_string())

    # class_weight="balanced" costs more for rare classes, without inventing synthetic rows
    rf = RandomForestClassifier(
        n_estimators=150,
        max_depth=25,
        class_weight="balanced",
        n_jobs=-1,
        random_state=42,
    )
    print("\nTraining multiclass Random Forest (this may take a few minutes)...")
    rf.fit(X_train, y_train)

    y_pred = rf.predict(X_test)

    print("\n=== Classification Report ===")
    report_txt = classification_report(y_test, y_pred, zero_division=0)
    print(report_txt)

    report_dict = classification_report(
        y_test, y_pred, zero_division=0, output_dict=True
    )
    macro_f1 = f1_score(y_test, y_pred, average="macro")
    weighted_f1 = f1_score(y_test, y_pred, average="weighted")
    print(f"Macro F1 (treats every class equally): {macro_f1:.4f}")
    print(f"Weighted F1 (weighted by class size):  {weighted_f1:.4f}")

    # Flag classes with very few test examples — their metrics are statistically shaky
    test_counts = y_test.value_counts()
    fragile = test_counts[test_counts < 10]
    if len(fragile):
        print(
            "\nWARNING — classes with <10 test samples (metrics unreliable, report honestly):"
        )
        print(fragile.to_string())

    cm = confusion_matrix(y_test, y_pred, labels=sorted(y_test.unique()))
    cm_df = pd.DataFrame(
        cm, index=sorted(y_test.unique()), columns=sorted(y_test.unique())
    )

    REPORTS_DIR.mkdir(exist_ok=True)
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(rf, MODELS_DIR / "rf_multiclass.joblib")
    cm_df.to_csv(REPORTS_DIR / "multiclass_confusion_matrix.csv")
    (REPORTS_DIR / "multiclass_report.json").write_text(
        json.dumps(
            {
                "per_class": report_dict,
                "macro_f1": macro_f1,
                "weighted_f1": weighted_f1,
            },
            indent=2,
        )
    )
    print("\nSaved model to models/rf_multiclass.joblib")
    print("Saved confusion matrix to reports/multiclass_confusion_matrix.csv")


if __name__ == "__main__":
    main()
