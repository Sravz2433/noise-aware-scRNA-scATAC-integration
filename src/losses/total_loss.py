# src/losses/total_loss.py

import torch

from .reconstruction import (
    reconstruction_loss
)

from .kl_loss import (
    kl_divergence_loss
)

from .noise_regularization import (
    noise_regularization_loss
)

from .contrastive import (
    cross_modal_contrastive_loss
)


class TotalLoss:
    """
    Total objective for the
    Noise-Aware Multimodal VAE-Transformer.

    First training stage:

        RNA reconstruction
        +
        ATAC reconstruction
        +
        KL
        +
        QC/noise supervision

    Contrastive learning is available but disabled
    by default.
    """

    def __init__(
        self,
        rna_weight=1.0,
        atac_weight=1.0,
        kl_weight=0.001,
        noise_weight=1.0,
        contrastive_weight=0.0,
        noise_magnitude_weight=0.001
    ):

        self.rna_weight = (
            rna_weight
        )

        self.atac_weight = (
            atac_weight
        )

        self.kl_weight = (
            kl_weight
        )

        self.noise_weight = (
            noise_weight
        )

        self.contrastive_weight = (
            contrastive_weight
        )

        self.noise_magnitude_weight = (
            noise_magnitude_weight
        )

    def __call__(
        self,
        outputs,
        rna_target,
        atac_target,
        qc_target
    ):
        """
        Calculate total loss.

        Parameters
        ----------
        outputs : dict
            Output dictionary from the model.

        rna_target : torch.Tensor
            [B, 2000]

        atac_target : torch.Tensor
            [B, 111649]

        qc_target : torch.Tensor
            [B, 14]

        Returns
        -------
        total_loss : torch.Tensor

        loss_dict : dict
        """

        # ====================================================
        # 1. Reconstruction
        # ====================================================

        reconstruction = reconstruction_loss(

            outputs[
                "rna_reconstruction"
            ],

            rna_target,

            outputs[
                "atac_reconstruction"
            ],

            atac_target,

            rna_weight=self.rna_weight,

            atac_weight=self.atac_weight
        )

        # ====================================================
        # 2. KL
        # ====================================================

        kl_loss = kl_divergence_loss(
            outputs["mu"],
            outputs["logvar"]
        )

        # ====================================================
        # 3. Noise / QC
        # ====================================================

        noise = noise_regularization_loss(

            outputs["z_noise"],

            outputs["qc_prediction"],

            qc_target,

            magnitude_weight=(
                self.noise_magnitude_weight
            )
        )

        # ====================================================
        # 4. Optional contrastive loss
        # ====================================================

        if self.contrastive_weight > 0:

            contrastive_loss = (
                cross_modal_contrastive_loss(

                    outputs["h_rna"],

                    outputs["h_atac"]
                )
            )

        else:

            contrastive_loss = torch.zeros(
                (),
                device=outputs[
                    "z"
                ].device
            )

        # ====================================================
        # 5. Total
        # ====================================================

        total = (

            reconstruction[
                "reconstruction_loss"
            ]

            +

            self.kl_weight
            * kl_loss

            +

            self.noise_weight
            * noise[
                "noise_loss"
            ]

            +

            self.contrastive_weight
            * contrastive_loss
        )

        # ====================================================
        # Return individual terms
        # ====================================================

        loss_dict = {

            "total_loss":
                total,

            "rna_loss":
                reconstruction[
                    "rna_loss"
                ],

            "atac_loss":
                reconstruction[
                    "atac_loss"
                ],

            "reconstruction_loss":
                reconstruction[
                    "reconstruction_loss"
                ],

            "kl_loss":
                kl_loss,

            "qc_loss":
                noise[
                    "qc_loss"
                ],

            "noise_magnitude_loss":
                noise[
                    "noise_magnitude_loss"
                ],

            "noise_loss":
                noise[
                    "noise_loss"
                ],

            "contrastive_loss":
                contrastive_loss
        }

        return total, loss_dict