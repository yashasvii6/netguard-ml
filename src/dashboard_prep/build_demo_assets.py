"""Precompute lightweight JSON assets for the custom dashboard: real sampled flows
(for live demo classification) and real aggregate stats (for the hero gauge/KPIs)."""

import json
from pathlib import Path

import pandas as pd

DATA_DIR = Path("data/processed")
REPORTS_DIR = Path("reports")
OUT_DIR = Path("dashboard/assets")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    X_test = pd.read_parquet(DATA_DIR / "X_test.parquet")
    y_bin = pd.read_parquet(DATA_DIR / "ybin_test.parquet")["binary_label"]
    y_multi = pd.read_parquet(DATA_DIR / "ymulti_test.parquet")["multiclass_label"]

    # --- demo samples: 150 benign + 150 attack, real rows, for the "classify" button ---
    benign_idx = y_bin[y_bin == 0].sample(150, random_state=1).index
    attack_idx = y_bin[y_bin == 1].sample(150, random_state=1).index
    sample_idx = benign_idx.append(attack_idx)

    samples = []
    for idx in sample_idx:
        samples.append(
            {
                "features": {k: float(v) for k, v in X_test.loc[idx].items()},
                "true_label": "ATTACK" if y_bin.loc[idx] == 1 else "BENIGN",
                "true_attack_type": str(y_multi.loc[idx]),
            }
        )
    (OUT_DIR / "demo_samples.json").write_text(json.dumps(samples))
    print(f"Saved {len(samples)} demo samples")

    # --- aggregate stats for the hero gauge + KPI panels ---
    total, attacks = len(y_bin), int((y_bin == 1).sum())
    stats = {
        "total_flows": total,
        "normal_flows": total - attacks,
        "attack_flows": attacks,
        "attack_pct": round(attacks / total * 100, 2),
    }
    try:
        mc = json.loads((REPORTS_DIR / "multiclass_report.json").read_text())
        stats["macro_f1"] = round(mc["macro_f1"], 4)
        stats["weighted_f1"] = round(mc["weighted_f1"], 4)
    except FileNotFoundError:
        pass

    # --- risk score histogram (binned server-side so the browser never loads 499k rows) ---
    try:
        rs = pd.read_csv(REPORTS_DIR / "risk_scores.csv")
        score_col = next(
            (
                c
                for c in rs.columns
                if "risk_score" in c.lower() or c.lower() == "score"
            ),
            None,
        )
        if score_col:
            counts, edges = pd.cut(rs[score_col], bins=30, retbins=True)
            hist = counts.value_counts(sort=False)
            stats["risk_histogram"] = {
                "labels": [f"{edges[i]:.0f}" for i in range(len(edges) - 1)],
                "counts": hist.tolist(),
            }
        else:
            print(
                f"WARNING: no risk-score-like column found in risk_scores.csv (columns: {list(rs.columns)})"
            )
    except FileNotFoundError:
        print("WARNING: reports/risk_scores.csv not found, skipping histogram")

    (OUT_DIR / "stats.json").write_text(json.dumps(stats, indent=2))
    print("Saved dashboard/assets/stats.json:", stats)


if __name__ == "__main__":
    main()
