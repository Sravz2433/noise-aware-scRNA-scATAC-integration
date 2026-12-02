"""Reusable building blocks."""

import torch
import torch.nn as nn


class MLP(nn.Module):
    """Linear -> LayerNorm -> GELU -> Dropout (x n_hidden) -> Linear."""

    def __init__(self, in_dim, hidden_dim, out_dim, dropout=0.1, n_hidden=1):
        super().__init__()
        layers = []
        d = in_dim
        for _ in range(n_hidden):
            layers += [
                nn.Linear(d, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            ]
            d = hidden_dim
        layers.append(nn.Linear(d, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class _GradientReversal(torch.autograd.Function):
    """Identity in the forward pass; multiplies the gradient by -lambda backwards.

    Used for adversarial removal of QC information from z_bio: the adversary head
    tries to predict QC from z_bio, while the encoder receives the *reversed*
    gradient and learns to make that prediction fail.
    """

    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lam * grad_output, None


def grad_reverse(x, lam=1.0):
    return _GradientReversal.apply(x, lam)
