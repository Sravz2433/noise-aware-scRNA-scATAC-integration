# src/models/attention/transformers.py

import torch
import torch.nn as nn

from .cross_attention import (
    NoiseAwareCrossAttention
)


class NoiseAwareTransformerBlock(nn.Module):
    """
    Single noise-aware multimodal Transformer block.

    Inputs:
        RNA  [B,256]
        ATAC [B,256]
        Noise [B,32]

    Output:
        Integrated representation [B,256]
    """

    def __init__(
        self,
        embed_dim=256,
        noise_dim=32,
        num_heads=8,
        ff_dim=512,
        dropout=0.1
    ):
        super().__init__()

        # ----------------------------------------------------
        # Cross-modal attention
        # ----------------------------------------------------

        self.cross_attention = (
            NoiseAwareCrossAttention(
                embed_dim=embed_dim,
                noise_dim=noise_dim,
                num_heads=num_heads,
                dropout=dropout
            )
        )

        # ----------------------------------------------------
        # Feed-forward network
        # ----------------------------------------------------

        self.feed_forward = nn.Sequential(

            nn.Linear(
                embed_dim,
                ff_dim
            ),

            nn.GELU(),

            nn.Dropout(
                dropout
            ),

            nn.Linear(
                ff_dim,
                embed_dim
            )
        )

        # ----------------------------------------------------
        # Normalization
        # ----------------------------------------------------

        self.norm1 = nn.LayerNorm(
            embed_dim
        )

        self.norm2 = nn.LayerNorm(
            embed_dim
        )

        self.dropout = nn.Dropout(
            dropout
        )

    def forward(
        self,
        rna,
        atac,
        z_noise
    ):
        """
        Returns:

            integrated
            attention_info
        """

        # ----------------------------------------------------
        # Cross-modal attention
        # ----------------------------------------------------

        attended, attention_info = (
            self.cross_attention(
                rna,
                atac,
                z_noise
            )
        )

        # Residual connection

        x = self.norm1(
            attended +
            self.dropout(attended)
        )

        # ----------------------------------------------------
        # Feed-forward
        # ----------------------------------------------------

        ff = self.feed_forward(
            x
        )

        x = self.norm2(
            x +
            self.dropout(ff)
        )

        return (
            x,
            attention_info
        )


class NoiseAwareTransformer(nn.Module):
    """
    Full Noise-Aware Multimodal Transformer.

    Parameters
    ----------
    embed_dim : int
        Multimodal embedding dimension.

    noise_dim : int
        Technical noise latent dimension.

    num_heads : int
        Number of attention heads.

    num_layers : int
        Number of Transformer blocks.

    Output
    ------
    [B, embed_dim]
    """

    def __init__(
        self,
        embed_dim=256,
        noise_dim=32,
        num_heads=8,
        num_layers=2,
        ff_dim=512,
        dropout=0.1
    ):
        super().__init__()

        self.embed_dim = embed_dim
        self.noise_dim = noise_dim
        self.num_layers = num_layers

        self.layers = nn.ModuleList(
            [
                NoiseAwareTransformerBlock(
                    embed_dim=embed_dim,
                    noise_dim=noise_dim,
                    num_heads=num_heads,
                    ff_dim=ff_dim,
                    dropout=dropout
                )

                for _ in range(
                    num_layers
                )
            ]
        )

        self.output_norm = nn.LayerNorm(
            embed_dim
        )

    def forward(
        self,
        rna,
        atac,
        z_noise
    ):
        """
        Parameters
        ----------
        rna : [B,256]

        atac : [B,256]

        z_noise : [B,32]

        Returns
        -------
        integrated : [B,256]

        attention_history : list
        """

        x = None

        attention_history = []

        current_rna = rna

        current_atac = atac

        for layer in self.layers:

            x, attention_info = layer(
                current_rna,
                current_atac,
                z_noise
            )

            attention_history.append(
                attention_info
            )

            # Feed the integrated representation
            # back into both modality streams.
            current_rna = (
                current_rna + x
            )

            current_atac = (
                current_atac + x
            )

        integrated = self.output_norm(
            x
        )

        return (
            integrated,
            attention_history
        )