# src/losses/reconstruction.py

import torch
import torch.nn.functional as F


# ============================================================
# RNA reconstruction
# ============================================================

def rna_reconstruction_loss(
    reconstruction,
    target
):
    """
    Reconstruction loss for RNA.

    The RNA input has already undergone:
        normalization
        log1p transformation
        HVG selection

    Therefore MSE is used in the current representation space.

    Parameters
    ----------
    reconstruction : torch.Tensor
        [B, 2000]

    target : torch.Tensor
        [B, 2000]

    Returns
    -------
    torch.Tensor
        Scalar reconstruction loss.
    """

    if reconstruction.shape != target.shape:
        raise ValueError(
            "RNA reconstruction and target "
            "must have identical shapes."
        )

    return F.mse_loss(
        reconstruction,
        target
    )


# ============================================================
# ATAC reconstruction
# ============================================================

def atac_reconstruction_loss(
    reconstruction,
    target
):
    """
    Reconstruction loss for ATAC peak counts.

    The decoder produces unconstrained values.
    Softplus converts them into positive rates.

    Poisson negative log-likelihood is used because
    ATAC peak measurements are non-negative count data.

    Parameters
    ----------
    reconstruction : torch.Tensor
        Predicted ATAC values.

        [B, 111649]

    target : torch.Tensor
        Original ATAC peak counts.

        [B, 111649]

    Returns
    -------
    torch.Tensor
        Scalar ATAC reconstruction loss.
    """

    if reconstruction.shape != target.shape:
        raise ValueError(
            "ATAC reconstruction and target "
            "must have identical shapes."
        )

    # --------------------------------------------------------
    # Convert decoder output to positive rate
    # --------------------------------------------------------

    rate = F.softplus(
        reconstruction
    ) + 1e-6

    # --------------------------------------------------------
    # Poisson NLL
    #
    # reduction='mean' keeps the magnitude manageable
    # despite 111,649 peaks.
    # --------------------------------------------------------

    loss = F.poisson_nll_loss(
        rate,
        target,
        log_input=False,
        full=False,
        reduction="mean"
    )

    return loss


# ============================================================
# Combined reconstruction
# ============================================================

def reconstruction_loss(
    rna_reconstruction,
    rna_target,
    atac_reconstruction,
    atac_target,
    rna_weight=1.0,
    atac_weight=1.0
):
    """
    Combined RNA + ATAC reconstruction loss.
    """

    rna_loss = rna_reconstruction_loss(
        rna_reconstruction,
        rna_target
    )

    atac_loss = atac_reconstruction_loss(
        atac_reconstruction,
        atac_target
    )

    total = (
        rna_weight * rna_loss
        +
        atac_weight * atac_loss
    )

    return {
        "rna_loss": rna_loss,
        "atac_loss": atac_loss,
        "reconstruction_loss": total
    }