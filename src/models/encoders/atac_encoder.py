# src/models/encoders/atac_encoder.py

import torch
import torch.nn as nn


class ATACEncoder(nn.Module):
    """
    Encoder for single-cell ATAC accessibility.

    The model receives the 50-dimensional LSI
    representation generated during preprocessing.

    Input:
        [batch_size, 50]

    Output:
        [batch_size, 256]
    """

    def __init__(
        self,
        input_dim=50,
        hidden_dims=(128, 256),
        latent_dim=256,
        dropout=0.2
    ):
        super().__init__()

        self.input_dim = input_dim
        self.latent_dim = latent_dim

        self.network = nn.Sequential(

            # ------------------------------------------------
            # 50 → 128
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
            # 128 → 256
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
            # Final ATAC representation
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
            ATAC LSI representation.

        Shape:
            [batch_size, 50]

        Returns
        -------
        torch.Tensor
            ATAC latent representation.

        Shape:
            [batch_size, 256]
        """

        if x.ndim != 2:
            raise ValueError(
                "ATAC input must be a 2D tensor "
                "[batch_size, features]. "
                f"Received shape: {tuple(x.shape)}"
            )

        if x.shape[1] != self.input_dim:
            raise ValueError(
                f"Expected {self.input_dim} ATAC LSI "
                f"features, received {x.shape[1]}."
            )

        return self.network(x)