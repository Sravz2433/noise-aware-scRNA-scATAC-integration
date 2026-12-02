# src/training/data.py

import os

import torch
import scanpy as sc

from torch.utils.data import DataLoader

from src.dataset.dataloader import (
    MultiOmicsDataset
)


# ============================================================
# Paths
# ============================================================

PROCESSED_DIR = "data/processed"


# ============================================================
# Load one split
# ============================================================

def load_split(
    split,
    processed_dir=PROCESSED_DIR
):
    """
    Load one processed RNA + ATAC + QC split.
    """

    split_dir = os.path.join(
        processed_dir,
        split
    )

    rna_path = os.path.join(
        split_dir,
        "rna.h5ad"
    )

    atac_path = os.path.join(
        split_dir,
        "atac.h5ad"
    )

    qc_path = os.path.join(
        split_dir,
        "qc.pt"
    )

    # --------------------------------------------------------
    # Check files
    # --------------------------------------------------------

    for path in [
        rna_path,
        atac_path,
        qc_path
    ]:

        if not os.path.exists(path):

            raise FileNotFoundError(
                f"Processed file not found:\n{path}"
            )

    # --------------------------------------------------------
    # Load AnnData
    # --------------------------------------------------------

    rna = sc.read_h5ad(
        rna_path
    )

    atac = sc.read_h5ad(
        atac_path
    )

    # --------------------------------------------------------
    # Load QC
    # --------------------------------------------------------

    qc = torch.load(
        qc_path,
        map_location="cpu",
        weights_only=True
    )

    # --------------------------------------------------------
    # Alignment checks
    # --------------------------------------------------------

    if not rna.obs_names.equals(
        atac.obs_names
    ):

        raise ValueError(
            f"RNA/ATAC cell ordering mismatch "
            f"in {split} split."
        )

    if qc.shape[0] != rna.n_obs:

        raise ValueError(
            f"QC cells ({qc.shape[0]}) do not match "
            f"RNA cells ({rna.n_obs}) "
            f"in {split} split."
        )

    # --------------------------------------------------------
    # LSI check
    # --------------------------------------------------------

    if "X_lsi" not in atac.obsm:

        raise ValueError(
            f"X_lsi not found in ATAC "
            f"{split} split."
        )

    print()
    print(
        f"Loaded {split} split"
    )

    print(
        f"  RNA        : {rna.shape}"
    )

    print(
        f"  ATAC       : {atac.shape}"
    )

    print(
        f"  ATAC LSI   : {atac.obsm['X_lsi'].shape}"
    )

    print(
        f"  QC         : {qc.shape}"
    )

    return (
        rna,
        atac,
        qc
    )


# ============================================================
# Create dataloaders
# ============================================================

def create_training_dataloaders(
    batch_size=32,
    num_workers=0,
    processed_dir=PROCESSED_DIR
):
    """
    Load processed data and create
    train / validation / test DataLoaders.
    """

    # ========================================================
    # Load splits
    # ========================================================

    (
        rna_train,
        atac_train,
        qc_train
    ) = load_split(
        "train",
        processed_dir
    )

    (
        rna_val,
        atac_val,
        qc_val
    ) = load_split(
        "val",
        processed_dir
    )

    (
        rna_test,
        atac_test,
        qc_test
    ) = load_split(
        "test",
        processed_dir
    )

    # ========================================================
    # Dataset indices
    # ========================================================

    train_indices = range(
        rna_train.n_obs
    )

    val_indices = range(
        rna_val.n_obs
    )

    test_indices = range(
        rna_test.n_obs
    )

    # ========================================================
    # Datasets
    # ========================================================

    train_dataset = MultiOmicsDataset(
        rna_train,
        atac_train,
        qc_train,
        train_indices
    )

    val_dataset = MultiOmicsDataset(
        rna_val,
        atac_val,
        qc_val,
        val_indices
    )

    test_dataset = MultiOmicsDataset(
        rna_test,
        atac_test,
        qc_test,
        test_indices
    )

    # ========================================================
    # DataLoaders
    # ========================================================

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )

    # ========================================================
    # Summary
    # ========================================================

    print()
    print("=" * 70)
    print("TRAINING DATALOADERS")
    print("=" * 70)

    print(
        f"Train cells      : {len(train_dataset):,}"
    )

    print(
        f"Validation cells : {len(val_dataset):,}"
    )

    print(
        f"Test cells       : {len(test_dataset):,}"
    )

    print(
        f"Batch size       : {batch_size}"
    )

    print(
        f"Train batches    : {len(train_loader):,}"
    )

    print(
        f"Val batches      : {len(val_loader):,}"
    )

    print(
        f"Test batches     : {len(test_loader):,}"
    )

    return (
        train_loader,
        val_loader,
        test_loader
    )


# ============================================================
# Test
# ============================================================

if __name__ == "__main__":

    (
        train_loader,
        val_loader,
        test_loader
    ) = create_training_dataloaders(
        batch_size=32
    )

    batch = next(
        iter(train_loader)
    )

    print()
    print("=" * 70)
    print("DATALOADER TEST")
    print("=" * 70)

    print(
        "RNA input      :",
        batch["rna"].shape
    )

    print(
        "ATAC LSI       :",
        batch["atac"].shape
    )

    print(
        "ATAC target    :",
        batch["atac_target"].shape
    )

    print(
        "QC target      :",
        batch["qc"].shape
    )

    print(
        "Cell index     :",
        batch["cell_index"].shape
    )

    # --------------------------------------------------------
    # Assertions
    # --------------------------------------------------------

    assert batch["rna"].shape[1] == 2000

    assert batch["atac"].shape[1] == 50

    assert batch["atac_target"].shape[1] == 111649

    assert batch["qc"].shape[1] == 14

    assert torch.isfinite(
        batch["rna"]
    ).all()

    assert torch.isfinite(
        batch["atac"]
    ).all()

    assert torch.isfinite(
        batch["atac_target"]
    ).all()

    assert torch.isfinite(
        batch["qc"]
    ).all()

    print()
    print(
        "Training data loader test passed."
    )