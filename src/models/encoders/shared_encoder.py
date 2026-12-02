# src/models/encoders/shared_encoder.py

import torch
import torch.nn as nn


class SharedEncoder(nn.Module):
    """
    Shared multimodal encoder.

    Combines RNA and ATAC modality-specific
    representations into a shared representation.

    RNA:
        [batch_size, 256]

    ATAC:
        [batch_size, 256]

    Concatenated:
        [batch_size, 512]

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
        self.input_dim = (
            rna_dim +
            atac_dim
        )

        self.output_dim = output_dim

        self.network = nn.Sequential(

            # ------------------------------------------------
            # 512 → 512
            # ------------------------------------------------
            nn.Linear(
                self.input_dim,
                hidden_dim
            ),

            nn.LayerNorm(
                hidden_dim
            ),

            nn.GELU(),

            nn.Dropout(
                dropout
            ),

            # ------------------------------------------------
            # 512 → 256
            # ------------------------------------------------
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
        Combine RNA and ATAC latent representations.

        Parameters
        ----------
        rna_latent : torch.Tensor
            Shape [batch_size, 256]

        atac_latent : torch.Tensor
            Shape [batch_size, 256]

        Returns
        -------
        torch.Tensor
            Shared multimodal representation.

            Shape:
                [batch_size, 256]
        """

        # ----------------------------------------------------
        # Validate dimensions
        # ----------------------------------------------------

        if rna_latent.ndim != 2:
            raise ValueError(
                "RNA latent must be 2D. "
                f"Received: {tuple(rna_latent.shape)}"
            )

        if atac_latent.ndim != 2:
            raise ValueError(
                "ATAC latent must be 2D. "
                f"Received: {tuple(atac_latent.shape)}"
            )

        if rna_latent.shape[0] != atac_latent.shape[0]:
            raise ValueError(
                "RNA and ATAC batch sizes must match. "
                f"RNA: {rna_latent.shape[0]}, "
                f"ATAC: {atac_latent.shape[0]}"
            )

        if rna_latent.shape[1] != self.rna_dim:
            raise ValueError(
                f"Expected RNA latent dimension "
                f"{self.rna_dim}, "
                f"received {rna_latent.shape[1]}."
            )

        if atac_latent.shape[1] != self.atac_dim:
            raise ValueError(
                f"Expected ATAC latent dimension "
                f"{self.atac_dim}, "
                f"received {atac_latent.shape[1]}."
            )

        # ----------------------------------------------------
        # Multimodal fusion
        # ----------------------------------------------------

        combined = torch.cat(
            [
                rna_latent,
                atac_latent
            ],
            dim=1
        )

        # ----------------------------------------------------
        # Shared representation
        # ----------------------------------------------------

        shared = self.network(
            combined
        )

        return shared