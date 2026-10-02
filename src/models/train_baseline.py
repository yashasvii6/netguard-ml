"""Step 5: Train and evaluate baseline models for binary classification (BENIGN vs ATTACK)."""

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

DATA_DIR = Path("data/processed")
MODELS_DIR = Path("models")
REPORTS_DIR = Path("reports")


def load_data():
    X_train = pd.read_parquet(DATA_DIR / "X_train.parquet")
    X_test = pd.read_parquet(DATA_DIR / "X_test.parquet")
    y_train = pd.read_parquet(DATA_DIR / "ybin_train.parquet")["binary_label"]
    y_test = pd.read_parquet(DATA_DIR / "ybin_test.parquet")["binary_label"]
    return X_train, X_test, y_train, y_test


def evaluate(name, y_test, y_pred, y_proba):
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    fpr = fp / (fp + tn)  # false positive rate: benign wrongly flagged as attack
    fnr = fn / (
        fn + tp
    )  # false negative rate: attack wrongly passed as benign (the dangerous one)

    metrics = {
        "precision": round(precision_score(y_test, y_pred), 4),
        "recall": round(recall_score(y_test, y_pred), 4),
        "f1": round(f1_score(y_test, y_pred), 4),
        "roc_auc": round(roc_auc_score(y_test, y_proba), 4),
        "false_positive_rate": round(fpr, 4),
        "false_negative_rate": round(fnr, 4),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }
    print(f"\n=== {name} ===")
    print(classification_report(y_test, y_pred, target_names=["BENIGN", "ATTACK"]))
    print("Confusion matrix [[TN FP] [FN TP]]:")
    print(cm)
    print(
        f"False Positive Rate: {fpr:.4f}  |  False Negative Rate: {fnr:.4f}  (FN is the dangerous error)"
    )
    print(f"ROC-AUC: {metrics['roc_auc']}")
    return metrics


def main():
    MODELS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)
    X_train, X_test, y_train, y_test = load_data()

    results = {}

    # --- Logistic Regression needs scaled features; tree models do not ---
    scaler = StandardScaler().fit(X_train)  # fit ONLY on train, to avoid leakage
    X_train_scaled = scaler.transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print("Training Logistic Regression...")
    logreg = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    logreg.fit(X_train_scaled, y_train)
    pred = logreg.predict(X_test_scaled)
    proba = logreg.predict_proba(X_test_scaled)[:, 1]
    results["logistic_regression"] = evaluate(
        "Logistic Regression", y_test, pred, proba
    )
    joblib.dump(logreg, MODELS_DIR / "logreg_baseline.joblib")
    joblib.dump(scaler, MODELS_DIR / "scaler.joblib")

    print("\nTraining Random Forest...")
    rf = RandomForestClassifier(
        n_estimators=100,  # number of trees; more trees = more stable, slower
        max_depth=20,  # caps tree depth to reduce overfitting
        class_weight="balanced",
        n_jobs=-1,  # use all CPU cores
        random_state=42,
    )
    rf.fit(X_train, y_train)  # tree models don't need scaled features
    pred = rf.predict(X_test)
    proba = rf.predict_proba(X_test)[:, 1]
    results["random_forest"] = evaluate("Random Forest", y_test, pred, proba)
    joblib.dump(rf, MODELS_DIR / "rf_baseline.joblib")

    (REPORTS_DIR / "baseline_metrics.json").write_text(json.dumps(results, indent=2))
    print("\nSaved models to models/ and metrics to reports/baseline_metrics.json")


if __name__ == "__main__":
    main()
