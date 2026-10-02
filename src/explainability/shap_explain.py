"""Step 7: SHAP explainability for the binary Random Forest model.
Computes global feature importance (summary) and per-flow local explanations.
"""

from pathlib import Path

import joblib
import pandas as pd
import shap

DATA_DIR = Path("data/processed")
MODELS_DIR = Path("models")
REPORTS_DIR = Path("reports")


def main():
    rf = joblib.load(MODELS_DIR / "rf_baseline.joblib")
    X_test = pd.read_parquet(DATA_DIR / "X_test.parquet")

    # SHAP on the full test set is slow; a random sample is standard practice
    sample = X_test.sample(2000, random_state=42)

    print("Computing SHAP values (TreeExplainer, exact for tree models)...")

    explainer = shap.TreeExplainer(rf)
    shap_values = explainer.shap_values(sample)

    # ---------------------------------------------------------
    # Handle different SHAP output formats
    # ---------------------------------------------------------
    print("SHAP type:", type(shap_values))

    if isinstance(shap_values, list):
        print("SHAP output is a list")
        for i, value in enumerate(shap_values):
            print(f"Class {i} shape:", value.shape)

        # Binary classification:
        # class 1 = ATTACK
        sv_attack = shap_values[1]

    else:
        print("SHAP shape:", shap_values.shape)

        # Newer SHAP versions may return:
        # (samples, features, classes)
        if len(shap_values.shape) == 3:
            sv_attack = shap_values[:, :, 1]

        # Older/simpler format:
        # (samples, features)
        else:
            sv_attack = shap_values

    print("Attack SHAP shape:", sv_attack.shape)

    # ---------------------------------------------------------
    # Global feature importance
    # ---------------------------------------------------------
    mean_abs_shap = pd.Series(
        abs(sv_attack).mean(axis=0), index=sample.columns
    ).sort_values(ascending=False)

    print("\nTOP 15 FEATURES BY SHAP IMPORTANCE:")
    print(mean_abs_shap.head(15).to_string())

    # Save global importance
    REPORTS_DIR.mkdir(exist_ok=True)

    mean_abs_shap.to_csv(
        REPORTS_DIR / "shap_global_importance.csv", header=["mean_abs_shap"]
    )

    # Save explainer + sample for dashboard reuse
    joblib.dump(explainer, MODELS_DIR / "shap_explainer.joblib")

    sample.to_parquet(DATA_DIR / "shap_sample.parquet", index=False)

    # ---------------------------------------------------------
    # Explain ONE specific attack prediction
    # ---------------------------------------------------------
    attack_rows = sample[rf.predict(sample) == 1]

    if len(attack_rows):
        row = attack_rows.iloc[[0]]

        row_idx = sample.index.get_loc(row.index[0])

        contributions = pd.Series(sv_attack[row_idx], index=sample.columns).sort_values(
            key=abs, ascending=False
        )

        print("\n=== Example explanation for one ATTACK prediction ===")

        print(f"Model confidence: {rf.predict_proba(row)[0][1]:.1%}")

        print("Top contributing features (positive = pushes toward ATTACK):")

        print(contributions.head(5).to_string())

    print(
        "\nSaved: "
        "reports/shap_global_importance.csv, "
        "models/shap_explainer.joblib, "
        "data/processed/shap_sample.parquet"
    )


if __name__ == "__main__":
    main()
