# src/models/reparameterization.py

import torch
import torch.nn as nn


class Reparameterization(nn.Module):
    """
    VAE reparameterization module.

    Converts a deterministic shared representation into
    a probabilistic latent representation.

    Input:
        [batch_size, 256]

    Outputs:
        mu
        logvar
        z

    where:

        mu     : [batch_size, 64]
        logvar : [batch_size, 64]
        z      : [batch_size, 64]
    """

    def __init__(
        self,
        input_dim=256,
        latent_dim=64
    ):
        super().__init__()

        self.input_dim = input_dim
        self.latent_dim = latent_dim

        # ----------------------------------------------------
        # Mean
        # ----------------------------------------------------

        self.mu_layer = nn.Linear(
            input_dim,
            latent_dim
        )

        # ----------------------------------------------------
        # Log variance
        # ----------------------------------------------------

        self.logvar_layer = nn.Linear(
            input_dim,
            latent_dim
        )

    def forward(self, x):
        """
        Parameters
        ----------
        x : torch.Tensor
            Shared multimodal representation.

            Shape:
                [batch_size, 256]

        Returns
        -------
        z : torch.Tensor
            Sampled latent representation.

        mu : torch.Tensor
            Latent mean.

        logvar : torch.Tensor
            Latent log variance.
        """

        if x.ndim != 2:
            raise ValueError(
                "Input must be a 2D tensor "
                "[batch_size, features]. "
                f"Received: {tuple(x.shape)}"
            )

        if x.shape[1] != self.input_dim:
            raise ValueError(
                f"Expected input dimension "
                f"{self.input_dim}, "
                f"received {x.shape[1]}."
            )

        # ----------------------------------------------------
        # Latent parameters
        # ----------------------------------------------------

        mu = self.mu_layer(x)

        logvar = self.logvar_layer(x)

        # ----------------------------------------------------
        # Numerical stability
        # ----------------------------------------------------

        logvar = torch.clamp(
            logvar,
            min=-10.0,
            max=10.0
        )

        # ----------------------------------------------------
        # Reparameterization trick
        # ----------------------------------------------------

        std = torch.exp(
            0.5 * logvar
        )

        epsilon = torch.randn_like(
            std
        )

        z = (
            mu +
            epsilon * std
        )

        return z, mu, logvar