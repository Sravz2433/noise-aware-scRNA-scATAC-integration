# src/models/decoders/rna_decoder.py

import torch
import torch.nn as nn


class RNADecoder(nn.Module):
    """
    RNA decoder.

    Input:
        integrated latent [B, 256]

    Output:
        reconstructed RNA [B, 2000]
    """

    def __init__(
        self,
        latent_dim=256,
        hidden_dims=(512, 1024),
        output_dim=2000,
        dropout=0.2
    ):
        super().__init__()

        self.latent_dim = latent_dim
        self.output_dim = output_dim

        self.network = nn.Sequential(

            nn.Linear(
                latent_dim,
                hidden_dims[0]
            ),

            nn.LayerNorm(
                hidden_dims[0]
            ),

            nn.GELU(),

            nn.Dropout(
                dropout
            ),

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

            nn.Linear(
                hidden_dims[1],
                output_dim
            )
        )

    def forward(self, z):

        if z.ndim != 2:
            raise ValueError(
                "RNA decoder input must be 2D."
            )

        if z.shape[1] != self.latent_dim:
            raise ValueError(
                f"Expected latent dimension "
                f"{self.latent_dim}, "
                f"received {z.shape[1]}."
            )

        return self.network(z)