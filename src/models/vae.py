# src/models/vae.py

import torch
import torch.nn as nn

from .reparameterization import (
    Reparameterization
)


class MultimodalVAE(nn.Module):
    """
    Multimodal Variational Autoencoder latent module.

    Input:
        Fused RNA + ATAC representation

        [batch_size, 256]

    Output:
        z
        mu
        logvar

    Latent:
        [batch_size, 64]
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
        # Pre-latent representation
        # ----------------------------------------------------

        self.encoder = nn.Sequential(

            nn.Linear(
                input_dim,
                256
            ),

            nn.LayerNorm(
                256
            ),

            nn.GELU(),

            nn.Linear(
                256,
                128
            ),

            nn.LayerNorm(
                128
            ),

            nn.GELU()
        )

        # ----------------------------------------------------
        # Reparameterization
        # ----------------------------------------------------

        self.reparameterization = (
            Reparameterization(
                input_dim=128,
                latent_dim=latent_dim
            )
        )

    def forward(self, x):
        """
        Parameters
        ----------
        x : torch.Tensor

            Fused multimodal representation.

            Shape:
                [batch_size, 256]

        Returns
        -------
        dict
            Contains:

            z
            mu
            logvar
        """

        if x.ndim != 2:
            raise ValueError(
                "VAE input must be 2D."
            )

        if x.shape[1] != self.input_dim:
            raise ValueError(
                f"Expected input dimension "
                f"{self.input_dim}, "
                f"got {x.shape[1]}."
            )

        # ----------------------------------------------------
        # Encode fused representation
        # ----------------------------------------------------

        hidden = self.encoder(
            x
        )

        # ----------------------------------------------------
        # Sample latent
        # ----------------------------------------------------

        z, mu, logvar = (
            self.reparameterization(
                hidden
            )
        )

        return {
            "z": z,
            "mu": mu,
            "logvar": logvar
        }