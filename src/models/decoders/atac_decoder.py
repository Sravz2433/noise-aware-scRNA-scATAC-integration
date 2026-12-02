# src/models/decoders/atac_decoder.py

import torch
import torch.nn as nn


class ATACDecoder(nn.Module):
    """
    ATAC decoder for reconstructing the filtered peak matrix.

    Input:
        integrated latent [B, 256]

    Output:
        reconstructed ATAC peaks [B, 111649]

    Uses a low-rank factorized output projection to avoid
    an unnecessarily large dense 256 -> 111649 layer.
    """

    def __init__(
        self,
        latent_dim=256,
        hidden_dim=512,
        decoder_dim=256,
        output_dim=111649,
        rank=128,
        dropout=0.2
    ):
        super().__init__()

        self.latent_dim = latent_dim
        self.output_dim = output_dim
        self.rank = rank

        # ----------------------------------------------------
        # Latent processing
        # ----------------------------------------------------

        self.network = nn.Sequential(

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
                decoder_dim
            ),

            nn.LayerNorm(
                decoder_dim
            ),

            nn.GELU()
        )

        # ----------------------------------------------------
        # Low-rank output projection
        #
        # decoder representation
        #       ↓
        # rank-dimensional representation
        #       ↓
        # peak reconstruction
        # ----------------------------------------------------

        self.rank_projection = nn.Linear(
            decoder_dim,
            rank
        )

        self.peak_projection = nn.Linear(
            rank,
            output_dim,
            bias=True
        )

    def forward(self, z):

        if z.ndim != 2:
            raise ValueError(
                "ATAC decoder input must be 2D."
            )

        if z.shape[1] != self.latent_dim:
            raise ValueError(
                f"Expected latent dimension "
                f"{self.latent_dim}, "
                f"received {z.shape[1]}."
            )

        # ----------------------------------------------------
        # Decode latent
        # ----------------------------------------------------

        hidden = self.network(z)

        # ----------------------------------------------------
        # Low-rank representation
        # ----------------------------------------------------

        low_rank = self.rank_projection(
            hidden
        )

        # ----------------------------------------------------
        # Reconstruct all ATAC peaks
        # ----------------------------------------------------

        reconstruction = self.peak_projection(
            low_rank
        )

        return reconstruction