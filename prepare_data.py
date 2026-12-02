# prepare_data.py

import os
import random

import numpy as np
import torch

from src.dataset import (
    MultiomeLoader,
    calculate_rna_qc,
    calculate_atac_qc,
    load_barcode_metrics,
    merge_barcode_metrics,
    split_cells,
    fit_rna_preprocessing,
    transform_rna,
    fit_atac_preprocessing,
    transform_atac,
    MultiOmicsDataset,
    create_dataloader
)

from src.dataset.qc_targets import (
    build_qc_matrix,
    fit_qc_normalizer,
    transform_qc,
    qc_to_tensor
)



# ============================================================
# CONFIGURATION
# ============================================================

FILTERED_MATRIX = (
    "data/raw/"
    "pbmc10k_filtered.h5"
)

BARCODE_METRICS = (
    "data/raw/"
    "pbmc10k_barcode_metrics.csv"
)

RANDOM_SEED = 42

N_TOP_GENES = 2000

ATAC_MIN_CELLS = 10

LSI_COMPONENTS = 50

BATCH_SIZE = 128


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(seed)


# ============================================================
# MAIN
# ============================================================

def main():

    set_seed(
        RANDOM_SEED
    )

    print("\n")
    print("=" * 70)
    print("NOISE-AWARE MULTI-OMICS DATA PIPELINE")
    print("=" * 70)


    # ========================================================
    # 1. LOAD
    # ========================================================

    loader = MultiomeLoader(
        FILTERED_MATRIX
    )

    adata = loader.load()

    rna, atac = (
        loader.split_modalities(
            adata
        )
    )


    # ========================================================
    # 2. QC METRICS
    # ========================================================

    print("\n")
    print("=" * 70)
    print("CALCULATING QC")
    print("=" * 70)

    rna = calculate_rna_qc(
        rna
    )

    atac = calculate_atac_qc(
        atac
    )


    # ========================================================
    # 3. TECHNICAL BARCODE METRICS
    # ========================================================

    if os.path.exists(
        BARCODE_METRICS
    ):

        metrics = load_barcode_metrics(
            BARCODE_METRICS
        )

        rna, atac = merge_barcode_metrics(
            rna,
            atac,
            metrics
        )

    else:

        print(
            "\nBarcode metrics file not found."
        )


    # ========================================================
    # 4. PRINT QC
    # ========================================================

    print("\n")
    print("=" * 70)
    print("QC DISTRIBUTION")
    print("=" * 70)

    print("\nRNA:")

    print(
        rna.obs[
            [
                "total_counts",
                "n_genes_by_counts",
                "pct_counts_mt"
            ]
        ].describe()
    )

    print("\nATAC:")

    print(
        atac.obs[
            [
                "atac_total_counts",
                "atac_peaks_detected"
            ]
        ].describe()
    )


    # ========================================================
    # 5. VERIFY PAIRING
    # ========================================================

    assert rna.obs_names.equals(
        atac.obs_names
    )

    print(
        "\nPaired cells:",
        rna.n_obs
    )


    # ========================================================
    # 6. SPLIT CELLS
    # ========================================================

    print("\n")
    print("=" * 70)
    print("TRAIN / VALIDATION / TEST SPLIT")
    print("=" * 70)

    (
        train_idx,
        val_idx,
        test_idx
    ) = split_cells(
        rna,
        atac,
        train_size=0.70,
        val_size=0.15,
        test_size=0.15,
        random_state=RANDOM_SEED
    )
    
    # ============================================================
    # CELL IDs FOR QC TARGETS
    # ============================================================

    train_cells = rna.obs_names[train_idx]
    val_cells = rna.obs_names[val_idx]
    test_cells = rna.obs_names[test_idx]

    print(
        f"Train cells: {len(train_cells):,}"
    )

    print(
        f"Validation cells: {len(val_cells):,}"
    )

    print(
        f"Test cells: {len(test_cells):,}"
    )
    # ========================================================
    # 7. CREATE TEMPORARY TRAIN OBJECTS
    # ========================================================

    rna_train = rna[
        train_idx
    ].copy()
    
    np.arange(rna_train.n_obs)

    atac_train = atac[
        train_idx
    ].copy()
    np.arange(atac_train.n_obs)


    # ========================================================
    # 8. FIT RNA PREPROCESSING ON TRAIN
    # ========================================================

    print("\n")
    print("=" * 70)
    print("FITTING RNA PREPROCESSING")
    print("=" * 70)

    hvg_names = fit_rna_preprocessing(
        rna_train,
        n_top_genes=N_TOP_GENES
    )


    # ========================================================
    # 9. FIT ATAC PREPROCESSING ON TRAIN
    # ========================================================

    print("\n")
    print("=" * 70)
    print("FITTING ATAC PREPROCESSING")
    print("=" * 70)

    atac_params = fit_atac_preprocessing(
        atac_train,
        min_cells=ATAC_MIN_CELLS,
        n_lsi_components=LSI_COMPONENTS
    )


    # ========================================================
    # 10. TRANSFORM ALL SPLITS
    # ========================================================

    print("\n")
    print("=" * 70)
    print("TRANSFORMING DATA")
    print("=" * 70)

    # RNA
    rna_train = transform_rna(
        rna[
            train_idx
        ],
        hvg_names
    )

    rna_val = transform_rna(
        rna[
            val_idx
        ],
        hvg_names
    )

    rna_test = transform_rna(
        rna[
            test_idx
        ],
        hvg_names
    )


    # ATAC
    atac_train = transform_atac(
        atac[
            train_idx
        ],
        atac_params
    )

    atac_val = transform_atac(
        atac[
            val_idx
        ],
        atac_params
    )

    atac_test = transform_atac(
        atac[
            test_idx
        ],
        atac_params
    )


    # ========================================================
    # 11. VERIFY FINAL DATA
    # ========================================================

    print("\n")
    print("=" * 70)
    print("FINAL DATA")
    print("=" * 70)

    print(
        f"RNA train : {rna_train.shape}"
    )

    print(
        f"RNA val   : {rna_val.shape}"
    )

    print(
        f"RNA test  : {rna_test.shape}"
    )

    print()

    print(
        f"ATAC train: {atac_train.shape}"
    )

    print(
        f"ATAC val  : {atac_val.shape}"
    )

    print(
        f"ATAC test : {atac_test.shape}"
    )


    # ========================================================
    # 12. VERIFY CELL ALIGNMENT
    # ========================================================

    assert rna_train.obs_names.equals(
        atac_train.obs_names
    )

    assert rna_val.obs_names.equals(
        atac_val.obs_names
    )

    assert rna_test.obs_names.equals(
        atac_test.obs_names
    )

    print(
        "\nRNA/ATAC alignment verified."
    )

    # ============================================================
    # 13. TECHNICAL QC TARGETS
    # ============================================================

    print()
    print("=" * 70)
    print("BUILDING TECHNICAL QC TARGETS")
    print("=" * 70)


    # ------------------------------------------------------------
    # Build raw QC matrices
    # ------------------------------------------------------------

    qc_train_raw = build_qc_matrix(
        metrics,
        train_cells
    )

    qc_val_raw = build_qc_matrix(
        metrics,
        val_cells
    )

    qc_test_raw = build_qc_matrix(
        metrics,
        test_cells
    )


    # ------------------------------------------------------------
    # Fit normalizer ONLY on training data
    # ------------------------------------------------------------

    qc_params = fit_qc_normalizer(
        qc_train_raw
    )


    # ------------------------------------------------------------
    # Transform all splits
    # ------------------------------------------------------------

    qc_train = transform_qc(
        qc_train_raw,
        qc_params
    )

    qc_val = transform_qc(
        qc_val_raw,
        qc_params
    )

    qc_test = transform_qc(
        qc_test_raw,
        qc_params
    )


    # ------------------------------------------------------------
    # Convert to PyTorch tensors
    # ------------------------------------------------------------

    qc_train_tensor = qc_to_tensor(
        qc_train
    )

    qc_val_tensor = qc_to_tensor(
        qc_val
    )

    qc_test_tensor = qc_to_tensor(
        qc_test
    )


    print()
    print(
        "QC train:",
        qc_train_tensor.shape
    )

    print(
        "QC val  :",
        qc_val_tensor.shape
    )

    print(
        "QC test :",
        qc_test_tensor.shape
    )
    # ========================================================
    # 13. PYTORCH DATASETS
    # ========================================================

    train_dataset = MultiOmicsDataset(
        rna_train,
        atac_train,
        qc_train_tensor,
        np.arange(
            rna_train.n_obs
        )
    )

    val_dataset = MultiOmicsDataset(
        rna_val,
        atac_val,
        qc_val_tensor,
        np.arange(
            rna_val.n_obs
        )
    )

    test_dataset = MultiOmicsDataset(
        rna_test,
        atac_test,
        qc_test_tensor,
        np.arange(
            rna_test.n_obs
        )
    )


    # ========================================================
    # 14. DATALOADERS
    # ========================================================

    train_loader = create_dataloader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    val_loader = create_dataloader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    test_loader = create_dataloader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )


    # ========================================================
    # 15. TEST ONE BATCH
    # ========================================================

    batch = next(
        iter(train_loader)
    )

    print("\n")
    print("=" * 70)
    print("PYTORCH BATCH TEST")
    print("=" * 70)

    print(
        "RNA input       :",
        batch["rna"].shape
    )

    print(
        "ATAC LSI input  :",
        batch["atac"].shape
    )

    print(
        "ATAC target     :",
        batch["atac_target"].shape
    )

    print(
        "QC target       :",
        batch["qc"].shape
    )

    print(
        "Cell IDs        :",
        batch["cell_index"].shape
    )


    # --------------------------------------------------------
    # Shape checks
    # --------------------------------------------------------

    assert batch["rna"].shape == (
        128,
        2000
    )

    assert batch["atac"].shape == (
        128,
        50
    )

    assert batch["atac_target"].shape == (
        128,
        111649
    )

    assert batch["qc"].shape == (
        128,
        14
    )

    assert batch["cell_index"].shape == (
        128,
    )


    # --------------------------------------------------------
    # Dtype checks
    # --------------------------------------------------------

    assert (
        batch["rna"].dtype
        == torch.float32
    )

    assert (
        batch["atac"].dtype
        == torch.float32
    )

    assert (
        batch["atac_target"].dtype
        == torch.float32
    )

    assert (
        batch["qc"].dtype
        == torch.float32
    )


    # --------------------------------------------------------
    # Numerical checks
    # --------------------------------------------------------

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
        "PyTorch multimodal batch test passed."
    )
    
    # ============================================================
    # 16. SAVE PROCESSED DATA
    # ============================================================

    print()
    print("=" * 70)
    print("SAVING PROCESSED DATA")
    print("=" * 70)

    save_processed_data(
        rna_train,
        atac_train,
        qc_train_tensor,

        rna_val,
        atac_val,
        qc_val_tensor,

        rna_test,
        atac_test,
        qc_test_tensor
    )
    
    # ========================================================
    # 16. CHECK DEVICE
    # ========================================================

    device = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(
        f"\nTraining device: {device}"
    )

    print("\n")
    print("=" * 70)
    print("DATA PIPELINE SUCCESSFULLY COMPLETED")
    print("=" * 70)

def save_processed_data(
    rna_train,
    atac_train,
    qc_train_tensor,
    rna_val,
    atac_val,
    qc_val_tensor,
    rna_test,
    atac_test,
    qc_test_tensor,
    output_dir="data/processed"
):
    """
    Save already-prepared train/validation/test data.

    Preprocessing has already been fitted on training data,
    so this function only saves the resulting objects.
    """

    splits = {
        "train": (
            rna_train,
            atac_train,
            qc_train_tensor
        ),
        "val": (
            rna_val,
            atac_val,
            qc_val_tensor
        ),
        "test": (
            rna_test,
            atac_test,
            qc_test_tensor
        )
    }

    for split_name, (
        rna,
        atac,
        qc
    ) in splits.items():

        split_dir = os.path.join(
            output_dir,
            split_name
        )

        os.makedirs(
            split_dir,
            exist_ok=True
        )

        # ----------------------------------------------------
        # RNA
        # ----------------------------------------------------

        rna_path = os.path.join(
            split_dir,
            "rna.h5ad"
        )

        rna.write_h5ad(
            rna_path
        )

        # ----------------------------------------------------
        # ATAC
        # ----------------------------------------------------

        atac_path = os.path.join(
            split_dir,
            "atac.h5ad"
        )

        atac.write_h5ad(
            atac_path
        )

        # ----------------------------------------------------
        # QC
        # ----------------------------------------------------

        qc_path = os.path.join(
            split_dir,
            "qc.pt"
        )

        torch.save(
            qc,
            qc_path
        )

        print()
        print(
            f"Saved {split_name}:"
        )

        print(
            f"  RNA : {rna_path}"
        )

        print(
            f"  ATAC: {atac_path}"
        )

        print(
            f"  QC  : {qc_path}"
        )
if __name__ == "__main__":
    main()