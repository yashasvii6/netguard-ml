"""Step F: bar chart of how much of each traffic type the autoencoder flagged."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

scores = pd.read_parquet("data/processed/day_split/test_scores.parquet")
t = scores.groupby("Label")["flagged"].agg(["size", "mean"])
t["pct"] = t["mean"] * 100
t = t.sort_values("pct")

labels = [f"{name}*" if n < 50 else name for name, n in zip(t.index, t["size"])]
colors = ["#9aa5b1" if name == "BENIGN" else "#2a6f97" for name in t.index]

fig, ax = plt.subplots(figsize=(9, 6))
bars = ax.barh(labels, t["pct"], color=colors)
ax.bar_label(bars, labels=[f"{p:.1f}%" for p in t["pct"]], padding=3, fontsize=9)
ax.set_xlabel("Share of flows flagged (%)")
ax.set_title("What the autoencoder noticed without ever seeing an attack")
ax.set_xlim(0, 125)
fig.text(
    0.01,
    0.01,
    "Grey bar = normal traffic (false alarms).  * = fewer than 50 flows, treat with care.",
    fontsize=8,
)
fig.tight_layout(rect=(0, 0.03, 1, 1))

Path("reports").mkdir(exist_ok=True)
fig.savefig("reports/ae_catch_rate.png", dpi=150)
print("saved reports/ae_catch_rate.png")
