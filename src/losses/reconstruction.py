"""Reconstruction losses."""

import torch.nn.functional as F


def rna_loss(prediction, target):
    """MSE on standardised log-normalised HVG expression."""
    return F.mse_loss(prediction, target)


def atac_loss(logits, target):
    """Binary cross-entropy: peaks are binary (accessible / not).

    V1 used MSE on a 111k-dim sparse target, which is the wrong likelihood for
    binary data and is why ATAC MSE looked so large.
    """
    return F.binary_cross_entropy_with_logits(logits, target)
