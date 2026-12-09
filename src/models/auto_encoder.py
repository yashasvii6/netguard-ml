"""Step C: the autoencoder. 63 numbers in, squeezed to 8, rebuilt to 63."""

import torch
from torch import nn


class FlowAutoencoder(nn.Module):
    def __init__(self, n_features: int = 63, bottleneck: int = 8):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(n_features, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, bottleneck),
        )
        self.decoder = nn.Sequential(
            nn.Linear(bottleneck, 16),
            nn.ReLU(),
            nn.Linear(16, 32),
            nn.ReLU(),
            nn.Linear(32, n_features),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


if __name__ == "__main__":
    model = FlowAutoencoder()
    batch = torch.randn(5, 63)
    out = model(batch)
    print("in :", tuple(batch.shape))
    print("out:", tuple(out.shape))
    print("parameters:", sum(p.numel() for p in model.parameters()))
