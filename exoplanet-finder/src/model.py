"""Two-branch 1D CNN (AstroNet-style): global view (2001) + local view (201)."""
import torch
import torch.nn as nn


def conv_branch(chans, k=5, pool=5, stride=2, pm="zeros"):
    layers, cin = [], 1
    for cout in chans:
        layers += [nn.Conv1d(cin, cout, k, padding=k // 2, padding_mode=pm), nn.BatchNorm1d(cout), nn.ReLU(),
                   nn.Conv1d(cout, cout, k, padding=k // 2, padding_mode=pm), nn.BatchNorm1d(cout), nn.ReLU(),
                   nn.MaxPool1d(pool, stride, padding=pool // 2)]
        cin = cout
    layers += [nn.AdaptiveAvgPool1d(1), nn.Flatten()]  # size 1 divides any length (MPS-safe)
    return nn.Sequential(*layers), cin


class ExoNet(nn.Module):
    def __init__(self, use_global=True, use_local=True, dropout=0.4, circular=False):
        super().__init__()
        self.use_global, self.use_local = use_global, use_local
        n = 0
        if use_global:
            self.g, d = conv_branch([16, 32, 64, 128], pm="circular" if circular else "zeros"); n += d
        if use_local:
            self.l, d = conv_branch([16, 32, 64]); n += d
        self.head = nn.Sequential(nn.Linear(n, 128), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(128, 64), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(64, 1))

    def forward(self, g, l):  # g: (B,1,2001), l: (B,1,201); returns logits (B,)
        parts = []
        if self.use_global:
            parts.append(self.g(g))
        if self.use_local:
            parts.append(self.l(l))
        return self.head(torch.cat(parts, 1)).squeeze(1)
