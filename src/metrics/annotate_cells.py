# src/metrics/annotate_cells.py

import os

import numpy as np
import pandas as pd
import scanpy as sc
import celltypist

from celltypist import models


# ============================================================
# Configuration
# ============================================================

RAW_PATH = (
    "data/raw/pbmc10k_filtered.h5"
)

PROCESSED_TEST_RNA = (
    "data/processed/test/rna.h5ad"
)

LATENT_PATH = (
    "outputs/latent/test_latents.npz"
)

OUTPUT_DIR = (
    "outputs/annotations"
)

OUTPUT_CSV = (
    "outputs/annotations/test_cell_types.csv"
)

MODEL_NAME = (
    "Immune_All_Low.pkl"
)


# ============================================================
# Main
# ============================================================

def main():

    print("=" * 70)
    print("CELL-TYPE ANNOTATION FROM FULL RNA")
    print("=" * 70)

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    # ========================================================
    # Load test RNA metadata
    # ========================================================

    print()
    print("Loading processed test RNA metadata...")

    test_adata = sc.read_h5ad(
        PROCESSED_TEST_RNA
    )

    test_barcodes = (
        test_adata.obs_names.copy()
    )

    print(
        f"Test cells : {len(test_barcodes):,}"
    )

    # ========================================================
    # Load latent cell indices
    # ========================================================

    latent_data = np.load(
        LATENT_PATH
    )

    cell_indices = latent_data[
        "cell_index"
    ]

    if len(cell_indices) != len(
        test_barcodes
    ):

        raise ValueError(
            "Latent/test cell count mismatch."
        )

    print(
        f"Latent cells : "
        f"{len(cell_indices):,}"
    )

    # ========================================================
    # Load FULL 10x RNA
    # ========================================================

    print()
    print("=" * 70)
    print("LOADING FULL RNA MATRIX")
    print("=" * 70)

    full_adata = sc.read_10x_h5(
        RAW_PATH,
        gex_only=True
    )

    print(
        f"Full RNA cells  : "
        f"{full_adata.n_obs:,}"
    )

    print(
        f"Full RNA genes  : "
        f"{full_adata.n_vars:,}"
    )

    # ========================================================
    # Make gene names unique
    # ========================================================

    if not full_adata.var_names.is_unique:

        print(
            "Making gene names unique..."
        )

        full_adata.var_names_make_unique()

    # ========================================================
    # Match test cells by barcode
    # ========================================================

    common = (
        test_barcodes
        .intersection(
            full_adata.obs_names
        )
    )

    print()
    print(
        f"Test cells             : "
        f"{len(test_barcodes):,}"
    )

    print(
        f"Matched raw RNA cells  : "
        f"{len(common):,}"
    )

    if len(common) != len(
        test_barcodes
    ):

        missing = (
            len(test_barcodes)
            - len(common)
        )

        raise ValueError(
            f"{missing} test cell barcodes "
            "were not found in raw RNA."
        )

    # ========================================================
    # Reorder EXACTLY to test order
    # ========================================================

    full_adata = full_adata[
        test_barcodes
    ].copy()

    if not np.all(
        full_adata.obs_names
        == test_barcodes
    ):

        raise ValueError(
            "Cell ordering mismatch."
        )

    print(
        "Cell ordering verified."
    )

    # ========================================================
    # Normalize FULL RNA
    # ========================================================

    print()
    print("=" * 70)
    print("NORMALIZING FULL RNA")
    print("=" * 70)

    sc.pp.normalize_total(
        full_adata,
        target_sum=10000
    )

    sc.pp.log1p(
        full_adata
    )

    print(
        "Normalization : total count = 10,000"
    )

    print(
        "Transformation: log1p"
    )

    print(
        f"Annotation matrix : "
        f"{full_adata.shape}"
    )

    # ========================================================
    # Load CellTypist model
    # ========================================================

    print()
    print("=" * 70)
    print("LOADING CELLTYPIST MODEL")
    print("=" * 70)

    models.download_models(
        model=MODEL_NAME
    )

    model = models.Model.load(
        MODEL_NAME
    )

    print(
        model
    )

    # ========================================================
    # Run annotation
    # ========================================================

    print()
    print("=" * 70)
    print("RUNNING CELLTYPIST")
    print("=" * 70)

    predictions = celltypist.annotate(
        full_adata,
        model=model,
        mode="best match",
        majority_voting=False
    )

    # ========================================================
    # Extract labels
    # ========================================================

    labels = np.asarray(
        predictions.predicted_labels
    )

    if labels.ndim > 1:
        labels = labels.ravel()

    if len(labels) != len(
        test_barcodes
    ):

        raise ValueError(
            "Prediction count does not "
            "match test cells."
        )

    # ========================================================
    # Build result table
    # ========================================================

    result = pd.DataFrame(
        {
            "cell_index":
                cell_indices,

            "barcode":
                test_barcodes,

            "cell_type":
                labels
        }
    )

    # ========================================================
    # Confidence
    # ========================================================

    probability_matrix = (
        predictions.probability_matrix
    )

    if probability_matrix is not None:

        probabilities = np.asarray(
            probability_matrix
        )

        if probabilities.ndim == 2:

            result[
                "prediction_confidence"
            ] = probabilities.max(
                axis=1
            )

    # ========================================================
    # Save
    # ========================================================

    result.to_csv(
        OUTPUT_CSV,
        index=False
    )

    # ========================================================
    # Summary
    # ========================================================

    print()
    print("=" * 70)
    print("CELL-TYPE SUMMARY")
    print("=" * 70)

    print(
        result[
            "cell_type"
        ]
        .value_counts()
        .to_string()
    )

    print()
    print(
        f"Total annotated cells : "
        f"{len(result):,}"
    )

    print(
        f"Unique cell types     : "
        f"{result['cell_type'].nunique()}"
    )

    if (
        "prediction_confidence"
        in result.columns
    ):

        print()
        print(
            "Prediction confidence:"
        )

        print(
            result[
                "prediction_confidence"
            ].describe()
        )

    print()
    print(
        "Saved:"
    )

    print(
        OUTPUT_CSV
    )

    print()
    print("=" * 70)
    print("ANNOTATION COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()