"""KL, QC supervision, noise magnitude and branch-independence terms."""

import torch
import torch.nn.functional as F


def kl_divergence(mu, logvar):
    """KL( N(mu, sigma^2) || N(0, I) ), averaged over cells and latent dimensions."""
    return (-0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp())).mean()


def qc_regression_loss(prediction, target):
    return F.mse_loss(prediction, target)


def noise_magnitude(z_noise):
    return z_noise.pow(2).mean()


def cross_correlation_loss(a, b, eps=1e-6):
    """Mean squared cross-correlation between every dimension of a and of b.

    0 means the two branches are linearly uncorrelated. It is a *linear*
    independence penalty only; say so in the paper.
    """
    # unbiased=False so a batch of one cell gives 0 instead of NaN
    a = (a - a.mean(0)) / (a.std(0, unbiased=False) + eps)
    b = (b - b.mean(0)) / (b.std(0, unbiased=False) + eps)
    c = a.T @ b / a.shape[0]
    return c.pow(2).mean()
