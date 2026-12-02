# src/models/attention/cross_attention.py

import torch
import torch.nn as nn
import torch.nn.functional as F


class NoiseAwareCrossAttention(nn.Module):
    """
    Noise-aware cross-modal attention for RNA and ATAC.

    RNA representation:
        [batch_size, 256]

    ATAC representation:
        [batch_size, 256]

    Noise representation:
        [batch_size, 32]

    Output:
        [batch_size, 256]

    The noise representation is converted into a reliability
    gate that modulates the contribution of each modality
    before cross-modal attention.
    """

    def __init__(
        self,
        embed_dim=256,
        noise_dim=32,
        num_heads=8,
        dropout=0.1
    ):
        super().__init__()

        self.embed_dim = embed_dim
        self.noise_dim = noise_dim
        self.num_heads = num_heads

        # ----------------------------------------------------
        # Noise → modality reliability
        # ----------------------------------------------------

        self.noise_gate = nn.Sequential(
            nn.Linear(
                noise_dim,
                embed_dim
            ),

            nn.LayerNorm(
                embed_dim
            ),

            nn.GELU(),

            nn.Linear(
                embed_dim,
                2
            )
        )

        # ----------------------------------------------------
        # RNA queries ATAC
        # ----------------------------------------------------

        self.rna_to_atac = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )

        # ----------------------------------------------------
        # ATAC queries RNA
        # ----------------------------------------------------

        self.atac_to_rna = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )

        # ----------------------------------------------------
        # Fusion after bidirectional attention
        # ----------------------------------------------------

        self.output_projection = nn.Sequential(

            nn.Linear(
                embed_dim * 2,
                embed_dim
            ),

            nn.LayerNorm(
                embed_dim
            ),

            nn.GELU(),

            nn.Dropout(
                dropout
            )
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
        rna : torch.Tensor
            RNA representation.

            Shape:
                [B, 256]

        atac : torch.Tensor
            ATAC representation.

            Shape:
                [B, 256]

        z_noise : torch.Tensor
            Technical noise representation.

            Shape:
                [B, 32]

        Returns
        -------
        integrated : torch.Tensor

            Integrated cross-modal representation.

            Shape:
                [B, 256]

        attention_info : dict

            Attention weights and modality gates.
        """

        # ----------------------------------------------------
        # Validate dimensions
        # ----------------------------------------------------

        if rna.ndim != 2:
            raise ValueError(
                "RNA representation must be 2D."
            )

        if atac.ndim != 2:
            raise ValueError(
                "ATAC representation must be 2D."
            )

        if z_noise.ndim != 2:
            raise ValueError(
                "Noise representation must be 2D."
            )

        if rna.shape[0] != atac.shape[0]:
            raise ValueError(
                "RNA and ATAC batch sizes must match."
            )

        if rna.shape[0] != z_noise.shape[0]:
            raise ValueError(
                "RNA and noise batch sizes must match."
            )

        if rna.shape[1] != self.embed_dim:
            raise ValueError(
                f"Expected RNA dimension "
                f"{self.embed_dim}, got "
                f"{rna.shape[1]}."
            )

        if atac.shape[1] != self.embed_dim:
            raise ValueError(
                f"Expected ATAC dimension "
                f"{self.embed_dim}, got "
                f"{atac.shape[1]}."
            )

        if z_noise.shape[1] != self.noise_dim:
            raise ValueError(
                f"Expected noise dimension "
                f"{self.noise_dim}, got "
                f"{z_noise.shape[1]}."
            )

        # ----------------------------------------------------
        # Noise-aware modality gating
        # ----------------------------------------------------

        gate_logits = self.noise_gate(
            z_noise
        )

        gates = torch.softmax(
            gate_logits,
            dim=-1
        )

        rna_gate = gates[:, 0:1]

        atac_gate = gates[:, 1:2]

        # Apply reliability weighting
        rna_weighted = (
            rna *
            rna_gate
        )

        atac_weighted = (
            atac *
            atac_gate
        )

        # ----------------------------------------------------
        # Add sequence dimension
        #
        # [B,256] → [B,1,256]
        # ----------------------------------------------------

        rna_seq = rna_weighted.unsqueeze(1)

        atac_seq = atac_weighted.unsqueeze(1)

        # ----------------------------------------------------
        # RNA → ATAC
        #
        # RNA queries ATAC
        # ----------------------------------------------------

        rna_attended, rna_attention = (
            self.rna_to_atac(
                query=rna_seq,
                key=atac_seq,
                value=atac_seq,
                need_weights=True
            )
        )

        # ----------------------------------------------------
        # ATAC → RNA
        #
        # ATAC queries RNA
        # ----------------------------------------------------

        atac_attended, atac_attention = (
            self.atac_to_rna(
                query=atac_seq,
                key=rna_seq,
                value=rna_seq,
                need_weights=True
            )
        )

        # ----------------------------------------------------
        # Remove sequence dimension
        # ----------------------------------------------------

        rna_attended = (
            rna_attended.squeeze(1)
        )

        atac_attended = (
            atac_attended.squeeze(1)
        )

        # ----------------------------------------------------
        # Combine both directions
        # ----------------------------------------------------

        combined = torch.cat(
            [
                rna_attended,
                atac_attended
            ],
            dim=1
        )

        integrated = self.output_projection(
            combined
        )

        attention_info = {
            "rna_to_atac": rna_attention,
            "atac_to_rna": atac_attention,
            "rna_gate": rna_gate,
            "atac_gate": atac_gate
        }

        return (
            integrated,
            attention_info
        )