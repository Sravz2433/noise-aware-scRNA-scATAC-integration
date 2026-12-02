"""Modality-specific decoders from the integrated representation."""

import torch.nn as nn

from .blocks import MLP


class RNADecoder(nn.Module):
    """Predicts the standardised HVG expression (trained with MSE)."""

    def __init__(self, in_dim, out_dim, hidden_dim=512, dropout=0.1):
        super().__init__()
        self.net = MLP(in_dim, hidden_dim, out_dim, dropout)

    def forward(self, h):
        return self.net(h)


class ATACDecoder(nn.Module):
    """Predicts LOGITS of peak accessibility (trained with binary cross-entropy)."""

    def __init__(self, in_dim, n_peaks, hidden_dim=1024, dropout=0.1):
        super().__init__()
        self.net = MLP(in_dim, hidden_dim, n_peaks, dropout)

    def forward(self, h):
        return self.net(h)
