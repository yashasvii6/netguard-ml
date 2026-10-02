"""NetGuard ML - FastAPI backend.

Serves the trained intrusion detection models through a REST API.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# =========================================================
# Paths
# =========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"


# =========================================================
# Load models
# =========================================================

print("Loading NetGuard ML models...")

binary_model = joblib.load(MODELS_DIR / "rf_baseline.joblib")

multiclass_model = joblib.load(MODELS_DIR / "rf_multiclass.joblib")

shap_explainer = joblib.load(MODELS_DIR / "shap_explainer.joblib")


# =========================================================
# Feature schema
# =========================================================

# shap_sample contains the exact 63 feature columns
# used by the trained models.
feature_columns = list(pd.read_parquet(DATA_DIR / "shap_sample.parquet").columns)

print(f"Loaded {len(feature_columns)} features.")


# =========================================================
# Risk scoring configuration
# =========================================================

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
    """Convert a numeric risk score to a severity level."""

    if score < 25:
        return "LOW"

    if score < 50:
        return "MEDIUM"

    if score < 75:
        return "HIGH"

    return "CRITICAL"


def calculate_risk_score(
    attack_probability,
    attack_type,
):
    """Calculate the project risk score."""

    severity = SEVERITY_WEIGHTS.get(
        attack_type,
        0.75,
    )

    if attack_type == "BENIGN":
        score = attack_probability * 70

    else:
        score = attack_probability * 70 + severity * 30

    score = min(
        max(score, 0),
        100,
    )

    return score


# =========================================================
# FastAPI application
# =========================================================

app = FastAPI(
    title="NetGuard ML API",
    description=(
        "Machine-learning based network intrusion detection and risk scoring API."
    ),
    version="1.0.0",
)


# =========================================================
# Request schema
# =========================================================


class PredictionRequest(BaseModel):
    features: dict[str, float]


# =========================================================
# Health endpoint
# =========================================================


@app.get("/")
def root():
    return {
        "project": "NetGuard ML",
        "status": "running",
        "model": "Random Forest",
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "binary_model": "loaded",
        "multiclass_model": "loaded",
        "shap_explainer": "loaded",
        "feature_count": len(feature_columns),
    }


# =========================================================
# Prediction endpoint
# =========================================================


@app.post("/predict")
def predict(request: PredictionRequest):

    supplied_features = set(request.features.keys())

    expected_features = set(feature_columns)

    # -----------------------------------------------------
    # Check missing features
    # -----------------------------------------------------

    missing = sorted(expected_features - supplied_features)

    if missing:
        raise HTTPException(
            status_code=400,
            detail={
                "error": "Missing features",
                "missing_features": missing,
                "missing_count": len(missing),
            },
        )

    # -----------------------------------------------------
    # Check unexpected features
    # -----------------------------------------------------

    extra = sorted(supplied_features - expected_features)

    if extra:
        raise HTTPException(
            status_code=400,
            detail={
                "error": "Unexpected features",
                "unexpected_features": extra,
            },
        )

    # -----------------------------------------------------
    # Create feature dataframe in exact model order
    # -----------------------------------------------------

    row = pd.DataFrame(
        [[request.features[column] for column in feature_columns]],
        columns=feature_columns,
    )

    # -----------------------------------------------------
    # Binary prediction
    # -----------------------------------------------------

    binary_prediction = int(binary_model.predict(row)[0])

    binary_probabilities = binary_model.predict_proba(row)[0]

    attack_probability = float(binary_probabilities[1])

    prediction_label = "ATTACK" if binary_prediction == 1 else "NORMAL"

    # -----------------------------------------------------
    # Multiclass prediction
    # -----------------------------------------------------

    multiclass_probabilities = multiclass_model.predict_proba(row)[0]

    class_index = int(np.argmax(multiclass_probabilities))

    attack_type = str(multiclass_model.classes_[class_index])

    class_confidence = float(multiclass_probabilities[class_index])

    # -----------------------------------------------------
    # Risk score
    # -----------------------------------------------------

    risk_score = calculate_risk_score(
        attack_probability,
        attack_type,
    )

    risk_level = get_risk_level(risk_score)

    # -----------------------------------------------------
    # SHAP explanation
    # -----------------------------------------------------

    shap_values = shap_explainer.shap_values(row)

    # Handle different SHAP output formats
    if isinstance(shap_values, list):
        shap_attack = shap_values[1][0]

    else:
        shap_values = np.asarray(shap_values)

        if shap_values.ndim == 3:
            shap_attack = shap_values[0, :, 1]

        else:
            shap_attack = shap_values[0]

    contributions = pd.Series(
        shap_attack,
        index=feature_columns,
    ).sort_values(
        key=abs,
        ascending=False,
    )

    top_features = []

    for feature, contribution in contributions.head(5).items():
        top_features.append(
            {
                "feature": feature,
                "contribution": float(contribution),
                "direction": ("ATTACK" if contribution > 0 else "NORMAL"),
            }
        )

    # -----------------------------------------------------
    # Final API response
    # -----------------------------------------------------

    return {
        "prediction": prediction_label,
        "attack_probability": round(
            attack_probability,
            6,
        ),
        "attack_type": attack_type,
        "class_confidence": round(
            class_confidence,
            6,
        ),
        "risk_score": round(
            risk_score,
            2,
        ),
        "risk_level": risk_level,
        "top_features": top_features,
    }


from fastapi.staticfiles import StaticFiles

app.mount("/reports-data", StaticFiles(directory="reports"), name="reports-data")
app.mount("/console", StaticFiles(directory="dashboard", html=True), name="console")
