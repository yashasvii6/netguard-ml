"""Step 9: Risk scoring for network intrusion predictions.

Combines:
- Binary attack probability
- Multiclass predicted attack type
- Multiclass confidence
- Transparent attack-type severity weights

Produces a 0-100 risk score and LOW/MEDIUM/HIGH/CRITICAL level.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

DATA_DIR = Path("data/processed")
MODELS_DIR = Path("models")
REPORTS_DIR = Path("reports")


# ---------------------------------------------------------
# Project-defined severity weights
# ---------------------------------------------------------
# These are heuristic values for the project.
# They are NOT universal security severity ratings.
SEVERITY_WEIGHTS = {
    "BENIGN": 0.00,
    "Bot": 0.75,
    "DDoS": 0.90,
    "DoS GoldenEye": 0.85,
    "DoS Hulk": 0.85,
    "DoS Slowhttptest": 0.80,
    "DoS slowloris": 0.80,
    "FTP-Patator": 0.75,
    "SSH-Patator": 0.75,
    "Heartbleed": 1.00,
    "Infiltration": 1.00,
    "PortScan": 0.60,
    "Web Attack - Brute Force": 0.80,
    "Web Attack - Sql Injection": 0.90,
    "Web Attack - XSS": 0.85,
}


def get_risk_level(score):
    """Convert numeric risk score into a severity level."""

    if score < 25:
        return "LOW"

    elif score < 50:
        return "MEDIUM"

    elif score < 75:
        return "HIGH"

    else:
        return "CRITICAL"


def main():

    print("=" * 60)
    print("STEP 9 — RISK SCORING")
    print("=" * 60)

    # ---------------------------------------------------------
    # Load models
    # ---------------------------------------------------------
    binary_model = joblib.load(MODELS_DIR / "rf_baseline.joblib")

    multiclass_model = joblib.load(MODELS_DIR / "rf_multiclass.joblib")

    # ---------------------------------------------------------
    # Load test data
    # ---------------------------------------------------------
    X_test = pd.read_parquet(DATA_DIR / "X_test.parquet")

    print(f"Test samples: {len(X_test):,}")

    # ---------------------------------------------------------
    # Binary attack probability
    # ---------------------------------------------------------
    binary_probabilities = binary_model.predict_proba(X_test)

    # Probability of ATTACK
    attack_probability = binary_probabilities[:, 1]

    # ---------------------------------------------------------
    # Multiclass prediction
    # ---------------------------------------------------------
    multiclass_probabilities = multiclass_model.predict_proba(X_test)

    class_indices = np.argmax(multiclass_probabilities, axis=1)

    predicted_classes = multiclass_model.classes_[class_indices]

    class_confidence = np.max(multiclass_probabilities, axis=1)

    # ---------------------------------------------------------
    # Calculate risk score
    # ---------------------------------------------------------
    risk_scores = []
    risk_levels = []

    for attack_prob, attack_type in zip(attack_probability, predicted_classes):
        severity = SEVERITY_WEIGHTS.get(attack_type, 0.75)

        # 70% based on model's attack probability
        # 30% based on project-defined attack severity
        score = (attack_prob * 70) + (severity * 30)

        # A BENIGN prediction should not automatically
        # become HIGH risk merely because of the
        # multiclass severity component.
        if attack_type == "BENIGN":
            score = attack_prob * 70

        score = min(max(score, 0), 100)

        risk_scores.append(score)
        risk_levels.append(get_risk_level(score))

    # ---------------------------------------------------------
    # Create results dataframe
    # ---------------------------------------------------------
    results = pd.DataFrame(
        {
            "attack_probability": attack_probability,
            "predicted_attack_type": predicted_classes,
            "class_confidence": class_confidence,
            "risk_score": risk_scores,
            "risk_level": risk_levels,
        }
    )

    # ---------------------------------------------------------
    # Save complete risk results
    # ---------------------------------------------------------
    REPORTS_DIR.mkdir(exist_ok=True)

    results.to_csv(REPORTS_DIR / "risk_scores.csv", index=False)

    # ---------------------------------------------------------
    # Summary
    # ---------------------------------------------------------
    print("\nRISK LEVEL DISTRIBUTION:")
    print(results["risk_level"].value_counts().to_string())

    print("\nPREDICTED ATTACK TYPES:")
    print(results["predicted_attack_type"].value_counts().head(20).to_string())

    # ---------------------------------------------------------
    # Highest-risk flows
    # ---------------------------------------------------------
    top_risks = results.sort_values("risk_score", ascending=False).head(10)

    print("\nTOP 10 HIGHEST-RISK FLOWS:")
    print(top_risks.to_string(index=False))

    # ---------------------------------------------------------
    # Summary statistics
    # ---------------------------------------------------------
    print("\nRISK SCORE STATISTICS:")
    print(results["risk_score"].describe().to_string())

    print("\nSaved: reports/risk_scores.csv")

    print("\n" + "=" * 60)
    print("STEP 9 COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
