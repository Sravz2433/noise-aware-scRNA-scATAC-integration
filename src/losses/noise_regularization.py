# src/losses/noise_regularization.py

import torch
import torch.nn.functional as F


# ============================================================
# QC prediction loss
# ============================================================

def qc_prediction_loss(
    qc_prediction,
    qc_target
):
    """
    Technical noise supervision.

    z_noise → QC predictor → QC target

    Parameters
    ----------
    qc_prediction : torch.Tensor
        [B, 14]

    qc_target : torch.Tensor
        [B, 14]

    Returns
    -------
    torch.Tensor
        Scalar QC prediction loss.
    """

    if qc_prediction.shape != qc_target.shape:
        raise ValueError(
            "QC prediction and QC target "
            "must have identical shapes."
        )

    return F.mse_loss(
        qc_prediction,
        qc_target
    )


# ============================================================
# Noise magnitude regularization
# ============================================================

def noise_magnitude_regularization(
    z_noise
):
    """
    Prevent excessively large noise representations.

    This is a soft L2 regularization term.
    """

    return torch.mean(
        z_noise.pow(2)
    )


# ============================================================
# Combined noise loss
# ============================================================

def noise_regularization_loss(
    z_noise,
    qc_prediction,
    qc_target,
    magnitude_weight=0.001
):
    """
    Combined technical-noise objective.

    Main objective:
        predict technical QC from z_noise

    Auxiliary objective:
        prevent unbounded noise latent magnitude.
    """

    qc_loss = qc_prediction_loss(
        qc_prediction,
        qc_target
    )

    magnitude_loss = (
        noise_magnitude_regularization(
            z_noise
        )
    )

    total = (
        qc_loss
        +
        magnitude_weight * magnitude_loss
    )

    return {
        "qc_loss": qc_loss,
        "noise_magnitude_loss": magnitude_loss,
        "noise_loss": total
    }