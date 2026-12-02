# src/models/fusion.py

import torch
import torch.nn as nn


class MultimodalFusion(nn.Module):
    """
    Initial fusion of RNA and ATAC modality-specific
    representations.

    RNA:
        [batch_size, 256]

    ATAC:
        [batch_size, 256]

    Output:
        [batch_size, 256]
    """

    def __init__(
        self,
        rna_dim=256,
        atac_dim=256,
        hidden_dim=512,
        output_dim=256,
        dropout=0.2
    ):
        super().__init__()

        self.rna_dim = rna_dim
        self.atac_dim = atac_dim
        self.output_dim = output_dim

        self.network = nn.Sequential(

            nn.Linear(
                rna_dim + atac_dim,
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
                output_dim
            ),

            nn.LayerNorm(
                output_dim
            ),

            nn.GELU()
        )

    def forward(
        self,
        rna_latent,
        atac_latent
    ):
        """
        Parameters
        ----------
        rna_latent : torch.Tensor
            [batch_size, 256]

        atac_latent : torch.Tensor
            [batch_size, 256]

        Returns
        -------
        torch.Tensor
            Fused representation [batch_size, 256]
        """

        if rna_latent.ndim != 2:
            raise ValueError(
                "RNA latent must be 2D."
            )

        if atac_latent.ndim != 2:
            raise ValueError(
                "ATAC latent must be 2D."
            )

        if rna_latent.shape[0] != atac_latent.shape[0]:
            raise ValueError(
                "RNA and ATAC batch sizes must match."
            )

        if rna_latent.shape[1] != self.rna_dim:
            raise ValueError(
                f"Expected RNA dimension "
                f"{self.rna_dim}, got "
                f"{rna_latent.shape[1]}."
            )

        if atac_latent.shape[1] != self.atac_dim:
            raise ValueError(
                f"Expected ATAC dimension "
                f"{self.atac_dim}, got "
                f"{atac_latent.shape[1]}."
            )

        # Concatenate modalities
        combined = torch.cat(
            [
                rna_latent,
                atac_latent
            ],
            dim=1
        )

        # Learn multimodal representation
        fused = self.network(
            combined
        )

        return fused