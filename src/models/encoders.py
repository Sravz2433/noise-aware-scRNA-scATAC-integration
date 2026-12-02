"""Modality-specific encoders and the multimodal fusion block."""

import torch
import torch.nn as nn

from .blocks import MLP


class ModalityEncoder(nn.Module):
    """Maps one modality (HVG expression or ATAC LSI) to a `out_dim` vector."""

    def __init__(self, in_dim, out_dim=256, hidden_dim=512, dropout=0.1):
        super().__init__()
        self.net = MLP(in_dim, hidden_dim, out_dim, dropout)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, x):
        return self.norm(self.net(x))


class Fusion(nn.Module):
    """Concatenate RNA and ATAC representations and mix them with an MLP."""

    def __init__(self, dim=256, dropout=0.1):
        super().__init__()
        self.net = MLP(2 * dim, dim, dim, dropout)
        self.norm = nn.LayerNorm(dim)

    def forward(self, h_rna, h_atac):
        return self.norm(self.net(torch.cat([h_rna, h_atac], dim=-1)))
