# src/models/multimodal_model.py

import torch
import torch.nn as nn

from .encoders import (
    RNAEncoder,
    ATACEncoder
)

from .fusion import (
    MultimodalFusion
)

from .vae import (
    MultimodalVAE
)

from .noise_module import (
    NoiseModule
)

from .attention import (
    NoiseAwareTransformer
)

from .decoders import (
    RNADecoder,
    ATACDecoder
)


class NoiseAwareMultimodalVAETransformer(
    nn.Module
):
    """
    Complete Noise-Aware Multimodal
    VAE-Transformer framework.

    RNA:
        [B, 2000]

    ATAC:
        [B, 50] LSI representation

    Technical QC:
        [B, qc_dim]

    Outputs:
        RNA reconstruction
        ATAC reconstruction
        biological latent
        noise latent
        VAE parameters
        attention information
    """

    def __init__(
        self,

        # ----------------------------------------------------
        # Input dimensions
        # ----------------------------------------------------

        rna_input_dim=2000,
        atac_input_dim=50,

        # ----------------------------------------------------
        # Encoder dimensions
        # ----------------------------------------------------

        modality_dim=256,

        # ----------------------------------------------------
        # VAE
        # ----------------------------------------------------

        latent_dim=64,

        # ----------------------------------------------------
        # Noise decomposition
        # ----------------------------------------------------

        biological_dim=32,
        noise_dim=32,

        qc_dim=14,

        # ----------------------------------------------------
        # Transformer
        # ----------------------------------------------------

        num_heads=8,
        num_transformer_layers=2,
        transformer_ff_dim=512,

        # ----------------------------------------------------
        # Decoder
        # ----------------------------------------------------

        atac_output_dim=111649,

        # ----------------------------------------------------
        # Regularization
        # ----------------------------------------------------

        dropout=0.1
    ):
        super().__init__()

        self.rna_input_dim = rna_input_dim
        self.atac_input_dim = atac_input_dim
        self.modality_dim = modality_dim
        self.latent_dim = latent_dim
        self.biological_dim = biological_dim
        self.noise_dim = noise_dim
        self.qc_dim = qc_dim
        self.atac_output_dim = atac_output_dim

        # ====================================================
        # 1. RNA Encoder
        # ====================================================

        self.rna_encoder = RNAEncoder(
            input_dim=rna_input_dim,
            latent_dim=modality_dim,
            dropout=dropout
        )

        # ====================================================
        # 2. ATAC Encoder
        # ====================================================

        self.atac_encoder = ATACEncoder(
            input_dim=atac_input_dim,
            latent_dim=modality_dim,
            dropout=dropout
        )

        # ====================================================
        # 3. Multimodal Fusion
        # ====================================================

        self.fusion = MultimodalFusion(
            rna_dim=modality_dim,
            atac_dim=modality_dim,
            output_dim=modality_dim,
            dropout=dropout
        )

        # ====================================================
        # 4. VAE
        # ====================================================

        self.vae = MultimodalVAE(
            input_dim=modality_dim,
            latent_dim=latent_dim
        )

        # ====================================================
        # 5. Noise decomposition
        # ====================================================

        self.noise_module = NoiseModule(
            latent_dim=latent_dim,
            biological_dim=biological_dim,
            noise_dim=noise_dim,
            qc_dim=qc_dim,
            dropout=dropout
        )

        # ====================================================
        # 6. Noise-aware Transformer
        # ====================================================

        self.transformer = NoiseAwareTransformer(
            embed_dim=modality_dim,
            noise_dim=noise_dim,
            num_heads=num_heads,
            num_layers=num_transformer_layers,
            ff_dim=transformer_ff_dim,
            dropout=dropout
        )

        # ====================================================
        # 7. RNA Decoder
        # ====================================================

        self.rna_decoder = RNADecoder(
            latent_dim=modality_dim,
            output_dim=rna_input_dim,
            dropout=dropout
        )

        # ====================================================
        # 8. ATAC Decoder
        # ====================================================

        self.atac_decoder = ATACDecoder(
            latent_dim=modality_dim,
            output_dim=atac_output_dim,
            dropout=dropout
        )

    def forward(
        self,
        rna,
        atac
    ):
        """
        Forward pass.

        Parameters
        ----------
        rna : torch.Tensor

            RNA expression representation.

            Shape:
                [B, 2000]

        atac : torch.Tensor

            ATAC LSI representation.

            Shape:
                [B, 50]

        Returns
        -------
        dict
            Complete model outputs.
        """

        # ====================================================
        # 1. Modality-specific encoding
        # ====================================================

        h_rna = self.rna_encoder(
            rna
        )

        h_atac = self.atac_encoder(
            atac
        )

        # ====================================================
        # 2. Initial multimodal fusion
        # ====================================================

        h_fused = self.fusion(
            h_rna,
            h_atac
        )

        # ====================================================
        # 3. VAE latent
        # ====================================================

        vae_output = self.vae(
            h_fused
        )

        z = vae_output["z"]

        mu = vae_output["mu"]

        logvar = vae_output["logvar"]

        # ====================================================
        # 4. Noise decomposition
        # ====================================================

        (
            z_bio,
            z_noise,
            qc_prediction
        ) = self.noise_module(
            z
        )

        # ====================================================
        # 5. Noise-aware cross-modal Transformer
        # ====================================================

        (
            integrated,
            attention_history
        ) = self.transformer(
            h_rna,
            h_atac,
            z_noise
        )

        # ====================================================
        # 6. RNA reconstruction
        # ====================================================

        rna_reconstruction = (
            self.rna_decoder(
                integrated
            )
        )

        # ====================================================
        # 7. ATAC reconstruction
        # ====================================================

        atac_reconstruction = (
            self.atac_decoder(
                integrated
            )
        )

        # ====================================================
        # Return everything
        # ====================================================

        return {
            "rna_reconstruction":
                rna_reconstruction,

            "atac_reconstruction":
                atac_reconstruction,

            "h_rna":
                h_rna,

            "h_atac":
                h_atac,

            "h_fused":
                h_fused,

            "z":
                z,

            "mu":
                mu,

            "logvar":
                logvar,

            "z_bio":
                z_bio,

            "z_noise":
                z_noise,

            "qc_prediction":
                qc_prediction,

            "integrated":
                integrated,

            "attention":
                attention_history
        }