"""Step E: score every flow by how badly the autoencoder rebuilds it,
then see which attacks it catches without ever having seen one."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from auto_encoder import FlowAutoencoder
from sklearn.metrics import roc_auc_score

SPLIT_DIR = Path("data/processed/day_split")
CLIP = 10.0  # same clipping as training, applied to every flow


def errors(model, x, batch=50_000):
    out = []
    with torch.no_grad():
        for i in range(0, len(x), batch):
            b = torch.tensor(np.clip(x[i : i + batch], -CLIP, CLIP))
            out.append(((model(b) - b) ** 2).mean(dim=1).numpy())
    return np.concatenate(out)


model = FlowAutoencoder(n_features=63)
model.load_state_dict(torch.load("models/autoencoder.pt"))
model.eval()

val_err = errors(model, np.load(SPLIT_DIR / "val_x.npy"))
test_err = errors(model, np.load(SPLIT_DIR / "test_x.npy"))
meta = pd.read_parquet(SPLIT_DIR / "test_meta.parquet")

threshold = float(np.percentile(val_err, 99))
meta["error"] = test_err
meta["flagged"] = test_err > threshold
meta["is_attack"] = meta["Label"] != "BENIGN"

benign = meta[~meta["is_attack"]]
print(f"threshold (99th pct of Monday val): {threshold:.4f}")
print(f"false alarms on Monday val        : {(val_err > threshold).mean():.2%}")
print(f"false alarms on Tue-Fri benign    : {benign['flagged'].mean():.2%}")
print(
    f"ROC-AUC, benign vs attack         : {roc_auc_score(meta['is_attack'], meta['error']):.3f}"
)

table = (
    meta.groupby("Label")
    .agg(flows=("flagged", "size"), caught_pct=("flagged", "mean"))
    .assign(caught_pct=lambda t: (t["caught_pct"] * 100).round(1))
    .sort_values("caught_pct", ascending=False)
)
print("\nShare of each traffic type flagged (BENIGN row = false alarms):")
print(table.to_string())

meta.to_parquet(SPLIT_DIR / "test_scores.parquet", index=False)
Path("models/ae_threshold.txt").write_text(str(threshold))
