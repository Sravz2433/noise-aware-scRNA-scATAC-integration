# src/losses/kl_loss.py

import torch


def kl_divergence_loss(
    mu,
    logvar
):
    """
    VAE KL divergence.

    Computes:

        KL(q(z|x) || N(0,I))

    Parameters
    ----------
    mu : torch.Tensor
        [B, latent_dim]

    logvar : torch.Tensor
        [B, latent_dim]

    Returns
    -------
    torch.Tensor
        Scalar KL divergence.
    """

    if mu.shape != logvar.shape:
        raise ValueError(
            "mu and logvar must have identical shapes."
        )

    # --------------------------------------------------------
    # Standard VAE KL divergence
    # --------------------------------------------------------

    kl = -0.5 * (
        1
        + logvar
        - mu.pow(2)
        - logvar.exp()
    )

    # Mean over cells and latent dimensions

    kl = kl.mean()

    return kl