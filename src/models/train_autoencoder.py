"""Step D: train the autoencoder on normal Monday traffic only."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from auto_encoder import FlowAutoencoder
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

SPLIT_DIR = Path("data/processed/day_split")
MODEL_PATH = Path("models/autoencoder.pt")
LOG_PATH = Path("reports/ae_training_log.csv")
EPOCHS = 20
BATCH = 512
CLIP = 10.0  # tames the few extreme flows during training only

torch.manual_seed(42)

# clip train and val for stable learning; test stays untouched later
train_x = torch.tensor(np.clip(np.load(SPLIT_DIR / "train_x.npy"), -CLIP, CLIP))
val_x = torch.tensor(np.clip(np.load(SPLIT_DIR / "val_x.npy"), -CLIP, CLIP))

loader = DataLoader(TensorDataset(train_x), batch_size=BATCH, shuffle=True)
model = FlowAutoencoder(n_features=train_x.shape[1])
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.MSELoss()

history = []
for epoch in range(1, EPOCHS + 1):
    model.train()
    total = 0.0
    for (batch,) in loader:
        optimizer.zero_grad()
        loss = loss_fn(model(batch), batch)
        loss.backward()
        optimizer.step()
        total += loss.item() * len(batch)
    train_loss = total / len(train_x)

    model.eval()
    with torch.no_grad():
        val_loss = loss_fn(model(val_x), val_x).item()

    history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
    print(f"epoch {epoch:2d} | train {train_loss:.4f} | val {val_loss:.4f}")

MODEL_PATH.parent.mkdir(exist_ok=True)
torch.save(model.state_dict(), MODEL_PATH)
pd.DataFrame(history).to_csv(LOG_PATH, index=False)
print(f"saved {MODEL_PATH} and {LOG_PATH}")
