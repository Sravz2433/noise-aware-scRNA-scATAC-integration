# src/models/noise_module.py

import torch
import torch.nn as nn


class NoiseModule(nn.Module):
    """
    Noise-aware latent decomposition module.

    Input:
        z : [batch_size, 64]

    Output:
        z_bio   : [batch_size, 32]
        z_noise : [batch_size, 32]

    The noise representation is then used to predict
    observed technical QC variables.

    This allows the model to learn a latent representation
    explicitly associated with technical variation.
    """

    def __init__(
        self,
        latent_dim=64,
        biological_dim=32,
        noise_dim=32,
        qc_dim=16,
        hidden_dim=64,
        dropout=0.2
    ):
        super().__init__()

        if biological_dim + noise_dim != latent_dim:
            raise ValueError(
                "biological_dim + noise_dim must equal "
                "latent_dim."
            )

        self.latent_dim = latent_dim
        self.biological_dim = biological_dim
        self.noise_dim = noise_dim
        self.qc_dim = qc_dim

        # ====================================================
        # Biological representation
        # ====================================================

        self.biological_network = nn.Sequential(

            nn.Linear(
                latent_dim,
                hidden_dim
            ),

            nn.LayerNorm(
                hidden_dim
            ),

            nn.GELU(),

            nn.Dropout(
                dropout
            ),

            nn.Linear(
                hidden_dim,
                biological_dim
            )
        )

        # ====================================================
        # Technical noise representation
        # ====================================================

        self.noise_network = nn.Sequential(

            nn.Linear(
                latent_dim,
                hidden_dim
            ),

            nn.LayerNorm(
                hidden_dim
            ),

            nn.GELU(),

            nn.Dropout(
                dropout
            ),

            nn.Linear(
                hidden_dim,
                noise_dim
            )
        )

        # ====================================================
        # Technical QC predictor
        #
        # z_noise → technical variables
        # ====================================================

        self.qc_predictor = nn.Sequential(

            nn.Linear(
                noise_dim,
                hidden_dim
            ),

            nn.LayerNorm(
                hidden_dim
            ),

            nn.GELU(),

            nn.Dropout(
                dropout
            ),

            nn.Linear(
                hidden_dim,
                qc_dim
            )
        )

    def forward(self, z):
        """
        Parameters
        ----------
        z : torch.Tensor

            VAE latent representation.

            Shape:
                [batch_size, latent_dim]

        Returns
        -------
        z_bio : torch.Tensor

            Biological latent representation.

            Shape:
                [batch_size, biological_dim]

        z_noise : torch.Tensor

            Technical noise representation.

            Shape:
                [batch_size, noise_dim]

        qc_prediction : torch.Tensor

            Predicted technical QC variables.

            Shape:
                [batch_size, qc_dim]
        """

        # ----------------------------------------------------
        # Input validation
        # ----------------------------------------------------

        if z.ndim != 2:
            raise ValueError(
                "Latent input must be a 2D tensor "
                "[batch_size, latent_dim]. "
                f"Received: {tuple(z.shape)}"
            )

        if z.shape[1] != self.latent_dim:
            raise ValueError(
                f"Expected latent dimension "
                f"{self.latent_dim}, "
                f"received {z.shape[1]}."
            )

        # ----------------------------------------------------
        # Biological representation
        # ----------------------------------------------------

        z_bio = self.biological_network(
            z
        )

        # ----------------------------------------------------
        # Technical noise representation
        # ----------------------------------------------------

        z_noise = self.noise_network(
            z
        )

        # ----------------------------------------------------
        # Predict technical variables
        # ----------------------------------------------------

        qc_prediction = self.qc_predictor(
            z_noise
        )

        return (
            z_bio,
            z_noise,
            qc_prediction
        )