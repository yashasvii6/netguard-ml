"""Step 8: ROC-AUC and error analysis.

Evaluates:
1. Binary Random Forest: ROC-AUC, FP, FN, precision, recall, F1
2. Multiclass Random Forest: per-class FP/FN and multiclass ROC-AUC
3. Saves evaluation reports and ROC/confusion-matrix plots
"""

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize

DATA_DIR = Path("data/processed")
MODELS_DIR = Path("models")
REPORTS_DIR = Path("reports")


def load_labels(path):
    """Load a parquet label file and return it as a 1-D Series."""
    y = pd.read_parquet(path)

    # If parquet contains a single-column DataFrame
    if isinstance(y, pd.DataFrame):
        y = y.iloc[:, 0]

    return y.reset_index(drop=True)


def binary_evaluation():
    print("\n" + "=" * 60)
    print("BINARY RANDOM FOREST EVALUATION")
    print("=" * 60)

    rf = joblib.load(MODELS_DIR / "rf_baseline.joblib")

    X_test = pd.read_parquet(DATA_DIR / "X_test.parquet")
    y_test = load_labels(DATA_DIR / "ybin_test.parquet")

    print(f"Test samples: {len(X_test):,}")

    # Predictions
    y_pred = rf.predict(X_test)
    y_prob = rf.predict_proba(X_test)[:, 1]

    # ---------------------------------------------------------
    # ROC-AUC
    # ---------------------------------------------------------
    roc_auc = roc_auc_score(y_test, y_prob)

    print(f"\nROC-AUC: {roc_auc:.4f}")

    # ---------------------------------------------------------
    # Confusion matrix
    # ---------------------------------------------------------
    cm = confusion_matrix(y_test, y_pred)

    print("\nConfusion Matrix:")
    print(cm)

    # For binary classification:
    # [[TN, FP],
    #  [FN, TP]]

    tn, fp, fn, tp = cm.ravel()

    print("\nERROR ANALYSIS:")
    print(f"True Negatives  (TN): {tn:,}")
    print(f"False Positives (FP): {fp:,}")
    print(f"False Negatives (FN): {fn:,}")
    print(f"True Positives  (TP): {tp:,}")

    # ---------------------------------------------------------
    # Classification report
    # ---------------------------------------------------------
    report = classification_report(
        y_test,
        y_pred,
        output_dict=True,
        zero_division=0,
    )

    metrics = {
        "ROC_AUC": roc_auc,
        "False_Positives": fp,
        "False_Negatives": fn,
        "True_Positives": tp,
        "True_Negatives": tn,
        "Precision": report["1"]["precision"],
        "Recall": report["1"]["recall"],
        "F1": report["1"]["f1-score"],
    }

    metrics_df = pd.DataFrame([metrics])

    REPORTS_DIR.mkdir(exist_ok=True)

    metrics_df.to_csv(
        REPORTS_DIR / "binary_metrics.csv",
        index=False,
    )

    # ---------------------------------------------------------
    # ROC curve
    # ---------------------------------------------------------
    fpr, tpr, _ = roc_curve(y_test, y_prob)

    plt.figure(figsize=(8, 6))
    plt.plot(
        fpr,
        tpr,
        label=f"Random Forest (AUC = {roc_auc:.4f})",
    )
    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random classifier",
    )

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Binary Random Forest ROC Curve")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        REPORTS_DIR / "binary_roc_curve.png",
        dpi=200,
    )

    plt.close()

    # ---------------------------------------------------------
    # Confusion matrix plot
    # ---------------------------------------------------------
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["NORMAL", "ATTACK"],
    )

    disp.plot()
    plt.title("Binary Random Forest Confusion Matrix")
    plt.tight_layout()

    plt.savefig(
        REPORTS_DIR / "binary_confusion_matrix.png",
        dpi=200,
    )

    plt.close()

    print("\nSaved binary reports:")
    print("  reports/binary_metrics.csv")
    print("  reports/binary_roc_curve.png")
    print("  reports/binary_confusion_matrix.png")


def multiclass_evaluation():
    print("\n" + "=" * 60)
    print("MULTICLASS RANDOM FOREST EVALUATION")
    print("=" * 60)

    rf = joblib.load(MODELS_DIR / "rf_multiclass.joblib")

    X_test = pd.read_parquet(DATA_DIR / "X_test.parquet")
    y_test = load_labels(DATA_DIR / "ymulti_test.parquet")

    print(f"Test samples: {len(X_test):,}")

    # Predictions
    y_pred = rf.predict(X_test)
    y_prob = rf.predict_proba(X_test)

    classes = rf.classes_

    print(f"\nNumber of classes: {len(classes)}")
    print("Classes:")
    for cls in classes:
        print(f"  {cls}")

    # ---------------------------------------------------------
    # Multiclass ROC-AUC
    # ---------------------------------------------------------
    y_test_binary = label_binarize(
        y_test,
        classes=classes,
    )

    multiclass_auc_macro = roc_auc_score(
        y_test_binary,
        y_prob,
        multi_class="ovr",
        average="macro",
    )

    multiclass_auc_weighted = roc_auc_score(
        y_test_binary,
        y_prob,
        multi_class="ovr",
        average="weighted",
    )

    print(f"\nMulticlass ROC-AUC (macro): {multiclass_auc_macro:.4f}")

    print(f"Multiclass ROC-AUC (weighted): {multiclass_auc_weighted:.4f}")

    # ---------------------------------------------------------
    # Confusion matrix
    # ---------------------------------------------------------
    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=classes,
    )

    # ---------------------------------------------------------
    # Per-class FP/FN
    # ---------------------------------------------------------
    per_class_results = []

    for i, cls in enumerate(classes):
        # Actual positives for this class
        tp = cm[i, i]

        # False positives:
        # predicted as this class, but actually another class
        fp = cm[:, i].sum() - tp

        # False negatives:
        # actually this class, but predicted as another class
        fn = cm[i, :].sum() - tp

        # True negatives
        tn = cm.sum() - (tp + fp + fn)

        per_class_results.append(
            {
                "class": cls,
                "TP": tp,
                "FP": fp,
                "FN": fn,
                "TN": tn,
            }
        )

    error_df = pd.DataFrame(per_class_results)

    error_df.to_csv(
        REPORTS_DIR / "multiclass_fp_fn.csv",
        index=False,
    )

    print("\nPER-CLASS FALSE POSITIVES / FALSE NEGATIVES:")
    print(error_df.to_string(index=False))

    # ---------------------------------------------------------
    # Classification report
    # ---------------------------------------------------------
    report = classification_report(
        y_test,
        y_pred,
        labels=classes,
        output_dict=True,
        zero_division=0,
    )

    report_df = pd.DataFrame(report).transpose()

    report_df.to_csv(REPORTS_DIR / "multiclass_classification_report.csv")

    print("\nMulticlass classification report:")
    print(
        classification_report(
            y_test,
            y_pred,
            labels=classes,
            zero_division=0,
        )
    )

    # ---------------------------------------------------------
    # Save AUC summary
    # ---------------------------------------------------------
    auc_summary = pd.DataFrame(
        [
            {
                "multiclass_roc_auc_macro": multiclass_auc_macro,
                "multiclass_roc_auc_weighted": multiclass_auc_weighted,
            }
        ]
    )

    auc_summary.to_csv(
        REPORTS_DIR / "multiclass_auc.csv",
        index=False,
    )

    # ---------------------------------------------------------
    # Multiclass confusion matrix plot
    # ---------------------------------------------------------
    fig, ax = plt.subplots(figsize=(12, 10))

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=classes,
    )

    disp.plot(
        ax=ax,
        xticks_rotation=90,
    )

    plt.title("Multiclass Random Forest Confusion Matrix")
    plt.tight_layout()

    plt.savefig(
        REPORTS_DIR / "multiclass_confusion_matrix.png",
        dpi=200,
        bbox_inches="tight",
    )

    plt.close()

    print("\nSaved multiclass reports:")
    print("  reports/multiclass_auc.csv")
    print("  reports/multiclass_fp_fn.csv")
    print("  reports/multiclass_classification_report.csv")
    print("  reports/multiclass_confusion_matrix.png")


def main():
    binary_evaluation()
    multiclass_evaluation()

    print("\n" + "=" * 60)
    print("STEP 8 COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
