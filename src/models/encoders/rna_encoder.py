# src/models/encoders/rna_encoder.py

import torch
import torch.nn as nn


class RNAEncoder(nn.Module):
    """
    Encoder for single-cell RNA expression.

    Input:
        [batch_size, 2000]

    Output:
        [batch_size, 256]
    """

    def __init__(
        self,
        input_dim=2000,
        hidden_dims=(1024, 512),
        latent_dim=256,
        dropout=0.2
    ):
        super().__init__()

        self.input_dim = input_dim
        self.latent_dim = latent_dim

        self.network = nn.Sequential(

            # ------------------------------------------------
            # 2000 → 1024
            # ------------------------------------------------
            nn.Linear(
                input_dim,
                hidden_dims[0]
            ),

            nn.LayerNorm(
                hidden_dims[0]
            ),

            nn.GELU(),

            nn.Dropout(
                dropout
            ),

            # ------------------------------------------------
            # 1024 → 512
            # ------------------------------------------------
            nn.Linear(
                hidden_dims[0],
                hidden_dims[1]
            ),

            nn.LayerNorm(
                hidden_dims[1]
            ),

            nn.GELU(),

            nn.Dropout(
                dropout
            ),

            # ------------------------------------------------
            # 512 → 256
            # ------------------------------------------------
            nn.Linear(
                hidden_dims[1],
                latent_dim
            ),

            nn.LayerNorm(
                latent_dim
            ),

            nn.GELU()
        )

    def forward(self, x):
        """
        Forward pass.

        Parameters
        ----------
        x : torch.Tensor
            RNA expression matrix.

        Shape:
            [batch_size, 2000]

        Returns
        -------
        torch.Tensor
            RNA latent representation.

        Shape:
            [batch_size, 256]
        """

        if x.ndim != 2:
            raise ValueError(
                "RNA input must be a 2D tensor "
                "[batch_size, features]. "
                f"Received shape: {tuple(x.shape)}"
            )

        if x.shape[1] != self.input_dim:
            raise ValueError(
                f"Expected {self.input_dim} RNA features, "
                f"received {x.shape[1]}."
            )

        return self.network(x)