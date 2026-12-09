# NetGuard-ML — Machine Learning Network Intrusion Detection & Threat Analysis

A full-pipeline ML system that detects and classifies network intrusions from flow-level traffic data, with explainable predictions, a risk-scoring layer, a FastAPI backend, and a live threat-console dashboard.

**[Live dashboard demo →](http://127.0.0.1:8000/console)** *(run locally — see Setup)*

---

## Overview

NetGuard-ML takes labeled network flow data (CIC-IDS2017) and builds:
- A **binary classifier** (BENIGN vs ATTACK) and a **multiclass classifier** (14 specific attack types)
- **SHAP-based explainability** for every prediction — not just "attack," but *why*
- A **prototype risk-scoring layer** (LOW → CRITICAL)
- A **FastAPI** backend serving real-time predictions
- A custom web console for live traffic analysis and attack analytics

This was built as an academic project with production-style engineering discipline: every cleaning decision is logged, every metric is computed (not estimated), and a suspiciously perfect early result was investigated rather than accepted.

---

## Architecture

```mermaid
flowchart LR
    A[Raw CIC-IDS2017 CSVs] --> B[Clean & Dedupe]
    B --> C[Stratified Train/Test Split]
    C --> D[Random Forest — Binary]
    C --> E[Random Forest — Multiclass]
    D --> F[SHAP Explainer]
    E --> F
    F --> G[Risk Scoring]
    G --> H[FastAPI /predict]
    H --> I[Web Console]
    H --> J[Batch CSV Upload]
```

---

## Dataset

**CIC-IDS2017** — Canadian Institute for Cybersecurity, University of New Brunswick.
Source: https://www.unb.ca/cic/datasets/ids-2017.html

- 8 CSV files (Monday–Friday captures), 2,830,743 raw flows, 78 CICFlowMeter-extracted features + label
- 15 classes: BENIGN + 14 attack types (DoS variants, DDoS, PortScan, Bot, Brute Force, Web Attacks, Infiltration, Heartbleed)

### Cleaning (full log in `reports/cleaning_report.txt`)
| Step | Action | Why |
|---|---|---|
| 1 | Removed rows with inf/NaN | `Flow Bytes/s` divides by duration; zero-duration flows produce infinity |
| 2 | Removed impossible negative values | e.g. negative `Flow Duration` — corrupted rows |
| 3 | Dropped 8 constant columns | Zero information (e.g. `Bwd PSH Flags`) |
| 4 | Dropped 16 duplicated columns | Redundant, verified on full data not a sample |
| 5 | Removed duplicate rows (features + label) | Prevents train/test leakage from repeated automated attack traffic |

**Result:** 2,495,065 clean flows, 63 features, 82.95% BENIGN / 17.05% ATTACK.

Split: 80/20 stratified on the fine-grained label (`random_state=42`), so even an 11-row attack class (Heartbleed) appears in both sets.

---

## Why Trust the Results? (Leakage Investigation)

Random Forest scored ROC-AUC 1.0 on the first run — a result that demands scrutiny, not celebration. We verified it wasn't an artifact of leakage:

| Check | Result |
|---|---|
| Train/test exact-row overlap | 230 rows (0.046% of test set) — negligible |
| Top feature's share of total importance | 7.5% — no single dominant/leaking feature |
| 5-fold cross-validation F1 (train only) | 0.9967 ± 0.0002 — stable across folds |

**Conclusion:** the near-perfect score is real. CIC-IDS2017's attacks (especially volumetric DoS/DDoS/scans) are genuinely highly separable at the flow level — consistent with published results on this dataset, not a bug in the pipeline.

---

## Results

### Binary classification (BENIGN vs ATTACK)

| Model | Precision | Recall | F1 | ROC-AUC | FPR | FNR |
|---|---|---|---|---|---|---|
| Logistic Regression (baseline) | 0.802 | 0.972 | 0.879 | 0.990 | 0.0494 | 0.0280 |
| **Random Forest (final)** | **0.995** | **0.999** | **0.997** | **1.000** | **0.0011** | **0.0008** |

FNR (false negative rate — an undetected attack) is the metric we prioritize minimizing, since a missed attack is the costliest IDS failure. Random Forest misses only 72 of 85,106 attacks in the test set.

### Multiclass (attack-type identification)

- **Weighted F1: 0.998** — dominated by common, easily-separable classes
- **Macro F1: 0.797** — treats every class equally, revealing real weaknesses

| Class | F1 | Support | Note |
|---|---|---|---|
| DDoS, FTP-Patator, SSH-Patator | 0.998–1.000 | 643–25,599 | Essentially solved |
| PortScan, DoS Hulk/GoldenEye/Slowloris | 0.991–0.994 | 1,046–34,538 | Strong |
| Web Attack – Brute Force | 0.716 | 294 | Confusable with other HTTP-based attacks |
| Bot | 0.622 | 390 | High recall (0.987) but low precision (0.455) — model over-flags Bot |
| Web Attack – XSS | 0.490 | 130 | Weak — small, visually similar class |
| Web Attack – Sql Injection | 0.400 | 4 | Too few samples for reliable metrics |
| Infiltration | 0.769 | 7 | Too few samples for reliable metrics |
| Heartbleed | 0.000 | 1 | Single test example — not statistically meaningful |

**Macro vs weighted F1 is the single best illustration of why accuracy alone is misleading** for an imbalanced security dataset: a model can look near-perfect overall while badly failing rare, high-value classes.

**Class imbalance handling:** `class_weight="balanced"` was used instead of SMOTE. With classes as small as 4–7 test samples, SMOTE's nearest-neighbor interpolation has no meaningful neighborhood to interpolate from — synthetic samples would be arbitrary. This is a deliberate tradeoff, not an oversight.

---
## Can It Catch What It Has Never Seen?

The Random Forest above is excellent at attacks it studied in training. But real attackers do not announce themselves, so I asked a harder question: what if the model has never met an attack at all?

To find out, I built a small PyTorch autoencoder. It squeezes each flow's 63 numbers down to 8 and tries to rebuild the original. I trained it on Monday only, which in CIC-IDS2017 is pure normal traffic, so it learned what a calm network looks like and nothing else. Then I tested it on Tuesday to Friday, about two million flows it had never seen, attacks included. An attack that rebuilds badly sets off the alarm. The alarm line is the 99th percentile of the error on held-out Monday flows.

![What the autoencoder noticed](reports/ae_catch_rate.png)

**What it noticed:** PortScan (99.3%), slowloris (94.1%), Slowhttptest (89.9%) and DoS Hulk (82.1%), with ROC-AUC 0.936 overall.

**What it missed:** FTP-Patator, SSH-Patator, Bot and all three web attacks sit near 0%. My guess is that at flow level they look like ordinary conversations, since a password guess barely changes a flow's size or timing. DDoS (19.7%) and GoldenEye (26.6%) were also harder than expected.

**The sneaky finding:** the alarm fires on 1.0% of Monday's normal flows, as designed, but on 6.0% of normal flows from the other days. "Normal" is not one fixed thing, so a threshold learned on one day is too strict for the week.

Heartbleed (7 flows) and Infiltration (35) are too small to read much into, so they are starred on the chart.

Scripts: `day_split.py`, `scale.py`, `auto_encoder.py`, `train_autoencoder.py`, `score_autoencoder.py` and `plot_catch_rate.py`.

## Explainability

Every prediction includes a SHAP (TreeExplainer, exact for tree models) breakdown of the top contributing features, computed from the actual model — never hardcoded. Example API output:

```json
{
  "prediction": "ATTACK",
  "attack_type": "PortScan",
  "risk_level": "CRITICAL",
  "top_features": [
    {"feature": "Packet Length Std", "contribution": 0.061, "direction": "ATTACK"},
    {"feature": "Destination Port", "contribution": -0.054, "direction": "NORMAL"}
  ]
}
```

## Risk Scoring

A transparent, prototype severity layer (LOW/MEDIUM/HIGH/CRITICAL) combining model confidence with attack-type-specific severity weights (e.g. Heartbleed weighted higher than PortScan). **This is not an industry-standard CVSS-equivalent score** — it's a labeled, documented heuristic for demo and triage purposes.

---

## API

FastAPI backend (`api/main.py`):

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | GET | Model load status, feature count |
| `/predict` | POST | Single-flow prediction with SHAP explanation |
| `/console` | GET | Serves the web dashboard |

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"features": {...63 feature values...}}'
```

## Dashboard

Custom HTML/CSS/JS console (not a Streamlit template) served directly by FastAPI:
- **Overview** — live threat-share gauge, KPIs, risk distribution
- **Traffic Analyzer** — live single-flow classification + SHAP chart, batch CSV upload
- **Attack Analytics** — confusion matrix, per-class FP/FN breakdown
- **Model Spec** — model metadata, limitations

![Dashboard overview](screenshots/dashboard-overview.png)
![Traffic analyzer](screenshots/traffic-analyzer.png)

---

## Project Structure

```
netguard-ml/
├── api/                  # FastAPI backend
├── dashboard/            # Web console (HTML/CSS/JS)
├── src/
│   ├── preprocessing/    # Load, clean, split
│   ├── models/           # Train, evaluate, verify
│   ├── explainability/   # SHAP
│   ├── risk_scoring/
│   └── evaluation/       # ROC/AUC analysis
├── models/               # Trained artifacts (gitignored)
├── data/                 # Raw + processed (gitignored)
└── reports/              # Metrics, confusion matrices, cleaning log
```

## Setup

```bash
git clone https://github.com/yashasvii6/netguard-ml.git
cd netguard-ml
python -m venv .venv
.venv\Scripts\Activate.ps1          # Windows
pip install -r requirements.txt

# Download and prepare the dataset (not included in repo)
python src/preprocessing/download_data.py
python src/preprocessing/load_and_audit.py
python src/preprocessing/clean.py
python src/preprocessing/split.py

# Train models
python src/models/train_baseline.py
python src/models/train_multiclass.py
python src/explainability/shap_explain.py

# Autoencoder (PyTorch, CPU build)
pip install torch --index-url https://download.pytorch.org/whl/cpu
python src/preprocessing/day_split.py
python src/preprocessing/scale.py
python src/models/train_autoencoder.py
python src/models/score_autoencoder.py
python src/models/plot_catch_rate.py

# Run
python -m uvicorn api.main:app --reload
# → open http://127.0.0.1:8000/console
```

---

## Limitations

- Trained on CIC-IDS2017 (2017-era traffic patterns); real-world attack traffic evolves
- Risk scoring is a labeled prototype, not a validated industry severity standard
- Heartbleed, Infiltration, and SQL Injection classes have too few test samples (<10) for statistically reliable per-class metrics
- Hyperparameter tuning was deliberately skipped given strong baseline results and a fixed project timeline — documented tradeoff, not an oversight

## Future Improvements

- Expand rare-class data via targeted collection (not synthetic oversampling)
- Add a `/predict/batch` endpoint for efficient bulk inference
- Real-time packet capture integration (currently batch-flow based)
- Containerize with Docker for one-command deployment

---

## Author

Giduthuri Yashasvi — [GitHub](https://github.com/yashasvii6)