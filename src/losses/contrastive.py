# src/losses/contrastive.py

import torch
import torch.nn.functional as F


def cross_modal_contrastive_loss(
    rna_embedding,
    atac_embedding,
    temperature=0.1
):
    """
    Cross-modal InfoNCE loss.

    Each RNA cell is treated as the positive
    counterpart of the ATAC representation from
    the same cell.

    Parameters
    ----------
    rna_embedding : torch.Tensor
        [B, D]

    atac_embedding : torch.Tensor
        [B, D]

    temperature : float
        Contrastive temperature.

    Returns
    -------
    torch.Tensor
        Scalar contrastive loss.
    """

    if rna_embedding.shape != atac_embedding.shape:
        raise ValueError(
            "RNA and ATAC embeddings must have "
            "identical shapes."
        )

    # --------------------------------------------------------
    # Normalize embeddings
    # --------------------------------------------------------

    rna = F.normalize(
        rna_embedding,
        dim=1
    )

    atac = F.normalize(
        atac_embedding,
        dim=1
    )

    # --------------------------------------------------------
    # Similarity matrix
    # --------------------------------------------------------

    logits = (
        rna @ atac.T
    ) / temperature

    batch_size = (
        rna.shape[0]
    )

    labels = torch.arange(
        batch_size,
        device=rna.device
    )

    # --------------------------------------------------------
    # RNA → ATAC
    # --------------------------------------------------------

    loss_rna = F.cross_entropy(
        logits,
        labels
    )

    # --------------------------------------------------------
    # ATAC → RNA
    # --------------------------------------------------------

    loss_atac = F.cross_entropy(
        logits.T,
        labels
    )

    return 0.5 * (
        loss_rna + loss_atac
    )