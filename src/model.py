"""Model stage: the neural network and its loss function.

The network is a small MLP (multi-layer perceptron):

    input   [batch, n_features]
    Linear  -> [batch, 64]   ReLU   Dropout
    Linear  -> [batch, 32]   ReLU   Dropout
    Linear  -> [batch, 1]    one raw score ("logit") per title

ReLU lets the network learn non-linear patterns; Dropout randomly switches off
some neurons during training so the network cannot memorise the training set
(it does nothing in model.eval() mode).

Loss: BCEWithLogitsLoss, the standard loss for binary classification. It applies
the sigmoid itself (more numerically stable than Sigmoid + BCELoss), so the
model outputs raw logits. pos_weight (~3.8) makes each missed "highly rated"
title cost ~3.8x more, because they are only ~21% of the data; without it the
network could score well by mostly predicting "not high".
"""
from __future__ import annotations

import torch
from torch import nn

from src.config import DROPOUT, HIDDEN_SIZES


class RatingMLP(nn.Module):
    def __init__(self, n_features: int, hidden_sizes=HIDDEN_SIZES, dropout: float = DROPOUT):
        super().__init__()
        layers, size_in = [], n_features
        for size_out in hidden_sizes:
            layers += [nn.Linear(size_in, size_out), nn.ReLU(), nn.Dropout(dropout)]
            size_in = size_out
        layers.append(nn.Linear(size_in, 1))      # one logit per title
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)                         # [batch, 1] logits

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def make_loss(pos_weight: float) -> nn.BCEWithLogitsLoss:
    return nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight]))


def predict_proba(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Logits -> probability of 'highly rated' (0..1)."""
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(x))
