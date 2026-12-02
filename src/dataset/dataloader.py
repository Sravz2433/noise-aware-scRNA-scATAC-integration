# src/dataset/dataloader.py

import numpy as np
import torch

from torch.utils.data import (
    Dataset,
    DataLoader
)


class MultiOmicsDataset(Dataset):
    """
    Paired RNA + ATAC + QC dataset.

    Returns:

        rna         -> RNA model input
        atac        -> ATAC LSI model input
        atac_target -> full ATAC peak target
        qc          -> technical QC target
        cell_index  -> original local cell index
    """

    def __init__(
        self,
        rna,
        atac,
        qc,
        indices
    ):

        # ----------------------------------------------------
        # RNA / ATAC alignment
        # ----------------------------------------------------

        if not rna.obs_names.equals(
            atac.obs_names
        ):
            raise ValueError(
                "RNA and ATAC cells are not aligned."
            )

        # ----------------------------------------------------
        # QC validation
        # ----------------------------------------------------

        if len(qc) != rna.n_obs:
            raise ValueError(
                "QC matrix must have the same "
                "number of cells as RNA."
            )

        if len(qc) != atac.n_obs:
            raise ValueError(
                "QC matrix must have the same "
                "number of cells as ATAC."
            )

        # ----------------------------------------------------
        # Convert QC to tensor
        # ----------------------------------------------------

        if isinstance(qc, np.ndarray):

            qc = torch.from_numpy(
                qc.astype(np.float32)
            )

        elif not torch.is_tensor(qc):

            qc = torch.tensor(
                qc,
                dtype=torch.float32
            )

        if qc.ndim != 2:
            raise ValueError(
                "QC matrix must be 2-dimensional."
            )

        if qc.shape[0] != rna.n_obs:
            raise ValueError(
                "QC cell dimension does not "
                "match RNA."
            )

        if not torch.isfinite(qc).all():
            raise ValueError(
                "QC contains NaN or Inf."
            )

        # ----------------------------------------------------
        # Check LSI representation
        # ----------------------------------------------------

        if "X_lsi" not in atac.obsm:

            raise ValueError(
                "ATAC object does not contain "
                "'X_lsi'. Run ATAC preprocessing first."
            )

        if atac.obsm["X_lsi"].shape[0] != atac.n_obs:

            raise ValueError(
                "ATAC LSI representation does not "
                "match number of cells."
            )

        # ----------------------------------------------------
        # Store
        # ----------------------------------------------------

        self.rna = rna
        self.atac = atac
        self.qc = qc

        self.indices = np.asarray(
            indices,
            dtype=np.int64
        )

        # ----------------------------------------------------
        # Validate indices
        # ----------------------------------------------------

        if len(self.indices) == 0:

            raise ValueError(
                "Dataset contains no indices."
            )

        if np.any(self.indices < 0):

            raise ValueError(
                "Negative dataset index detected."
            )

        if np.any(
            self.indices >= rna.n_obs
        ):

            raise ValueError(
                "Dataset index exceeds number of cells."
            )

    def __len__(self):

        return len(
            self.indices
        )

    # ========================================================
    # Sparse → dense
    # ========================================================

    @staticmethod
    def to_dense_array(x):

        if hasattr(
            x,
            "toarray"
        ):
            x = x.toarray()

        return np.asarray(
            x,
            dtype=np.float32
        ).squeeze()

    # ========================================================
    # Get sample
    # ========================================================

    def __getitem__(
        self,
        idx
    ):

        cell_idx = int(
            self.indices[idx]
        )

        # ----------------------------------------------------
        # RNA
        # ----------------------------------------------------

        rna_x = self.to_dense_array(
            self.rna[
                cell_idx
            ].X
        )

        # ----------------------------------------------------
        # ATAC LSI
        #
        # This is the actual ATAC encoder input.
        # Expected: [50]
        # ----------------------------------------------------

        atac_lsi = np.asarray(
            self.atac.obsm[
                "X_lsi"
            ][cell_idx],
            dtype=np.float32
        )

        # ----------------------------------------------------
        # ATAC peak target
        #
        # Full filtered peak representation.
        # Expected: [111649]
        # ----------------------------------------------------

        atac_target = self.to_dense_array(
            self.atac[
                cell_idx
            ].X
        )

        # ----------------------------------------------------
        # QC
        # ----------------------------------------------------

        qc_x = self.qc[
            cell_idx
        ]

        # ----------------------------------------------------
        # Return
        # ----------------------------------------------------

        return {

            "rna":
                torch.from_numpy(
                    rna_x
                ),

            "atac":
                torch.from_numpy(
                    atac_lsi
                ),

            "atac_target":
                torch.from_numpy(
                    atac_target
                ),

            "qc":
                qc_x.clone(),

            "cell_index":
                torch.tensor(
                    cell_idx,
                    dtype=torch.long
                )
        }


# ============================================================
# DataLoader
# ============================================================

def create_dataloader(
    dataset,
    batch_size=128,
    shuffle=False,
    num_workers=0
):
    """
    Create PyTorch DataLoader.

    num_workers=0 is intentional for Windows
    development.
    """

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )