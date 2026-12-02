# src/dataset/qc_targets.py

import numpy as np
import pandas as pd
import torch


# ============================================================
# Technical QC features
# ============================================================

QC_FEATURES = [
    # -------------------------
    # RNA / GEX
    # -------------------------
    "gex_raw_reads",
    "gex_mapped_reads",
    "gex_exonic_umis",
    "gex_umis_count",
    "gex_genes_count",

    # -------------------------
    # ATAC
    # -------------------------
    "atac_raw_reads",
    "atac_lowmapq",
    "atac_dup_reads",
    "atac_chimeric_reads",
    "atac_mitochondrial_reads",
    "atac_fragments",
    "atac_TSS_fragments",
    "atac_peak_region_fragments",
    "atac_peak_region_cutsites",
]


# ============================================================
# Build QC matrix
# ============================================================

def build_qc_matrix(
    barcode_metrics,
    cell_ids,
    features=None
):
    """
    Construct technical QC matrix for paired cells.

    Parameters
    ----------
    barcode_metrics : pandas.DataFrame
        10x per-barcode metrics.

    cell_ids : pandas.Index or list
        Cell/barcode IDs from the RNA/ATAC dataset.

    features : list
        QC variables to retain.

    Returns
    -------
    qc : pandas.DataFrame

        Rows:
            cells

        Columns:
            technical QC variables
    """

    if features is None:
        features = QC_FEATURES

    metrics = barcode_metrics.copy()

    # --------------------------------------------------------
    # Determine barcode column
    # --------------------------------------------------------

    if "barcode" not in metrics.columns:
        raise ValueError(
            "Barcode metrics must contain "
            "a 'barcode' column."
        )

    metrics["barcode"] = (
        metrics["barcode"]
        .astype(str)
    )

    cell_ids = (
        pd.Index(cell_ids)
        .astype(str)
    )

    # --------------------------------------------------------
    # Remove duplicate barcode entries
    # --------------------------------------------------------

    metrics = metrics.drop_duplicates(
        subset="barcode",
        keep="first"
    )

    metrics = metrics.set_index(
        "barcode"
    )

    # --------------------------------------------------------
    # Check requested features
    # --------------------------------------------------------

    missing_features = [
        feature
        for feature in features
        if feature not in metrics.columns
    ]

    if missing_features:
        raise ValueError(
            "Missing QC features:\n"
            + "\n".join(
                missing_features
            )
        )

    # --------------------------------------------------------
    # Match cells
    # --------------------------------------------------------

    missing_cells = [
        cell
        for cell in cell_ids
        if cell not in metrics.index
    ]

    if missing_cells:
        raise ValueError(
            f"{len(missing_cells)} cells "
            "are missing from barcode metrics."
        )

    qc = metrics.loc[
        cell_ids,
        features
    ].copy()

    # --------------------------------------------------------
    # Numeric conversion
    # --------------------------------------------------------

    for feature in features:

        qc[feature] = pd.to_numeric(
            qc[feature],
            errors="coerce"
        )

    # --------------------------------------------------------
    # Missing values
    # --------------------------------------------------------

    if qc.isna().any().any():

        missing_count = (
            qc.isna()
            .sum()
            .sum()
        )

        raise ValueError(
            f"QC matrix contains "
            f"{missing_count} missing values."
        )

    # --------------------------------------------------------
    # Final checks
    # --------------------------------------------------------

    if not qc.index.equals(
        pd.Index(cell_ids)
    ):
        raise ValueError(
            "QC cell ordering does not "
            "match input cell ordering."
        )

    print()
    print("=" * 60)
    print("QC TARGET MATRIX")
    print("=" * 60)

    print(
        f"Cells    : {qc.shape[0]:,}"
    )

    print(
        f"Features : {qc.shape[1]:,}"
    )

    print()
    print("QC features:")

    for feature in features:
        print(
            f"  - {feature}"
        )

    return qc


# ============================================================
# Fit normalization on training data
# ============================================================

def fit_qc_normalizer(
    qc_train
):
    """
    Fit QC normalization using training data only.

    We use log1p transformation followed by
    mean/std standardization.

    Returns
    -------
    params : dict
        Parameters required to transform future data.
    """

    qc = qc_train.copy()

    # --------------------------------------------------------
    # Log transform
    # --------------------------------------------------------

    log_qc = np.log1p(
        qc.astype(
            np.float32
        )
    )

    # --------------------------------------------------------
    # Training mean/std
    # --------------------------------------------------------

    mean = log_qc.mean(
        axis=0
    )

    std = log_qc.std(
        axis=0
    )

    # Avoid division by zero
    std = std.replace(
        0,
        1.0
    )

    print()
    print("=" * 60)
    print("QC NORMALIZER FITTED")
    print("=" * 60)

    print(
        f"Training cells: "
        f"{len(qc_train):,}"
    )

    return {
        "features": list(
            qc.columns
        ),
        "mean": mean,
        "std": std
    }


# ============================================================
# Transform QC data
# ============================================================

def transform_qc(
    qc,
    params
):
    """
    Apply training-fitted QC normalization.
    """

    features = params[
        "features"
    ]

    mean = params[
        "mean"
    ]

    std = params[
        "std"
    ]

    # --------------------------------------------------------
    # Verify features
    # --------------------------------------------------------

    missing = [
        feature
        for feature in features
        if feature not in qc.columns
    ]

    if missing:
        raise ValueError(
            f"{len(missing)} QC features "
            "missing during transformation."
        )

    qc = qc[
        features
    ].copy()

    # --------------------------------------------------------
    # Log transform
    # --------------------------------------------------------

    log_qc = np.log1p(
        qc.astype(
            np.float32
        )
    )

    # --------------------------------------------------------
    # Training normalization
    # --------------------------------------------------------

    normalized = (
        log_qc - mean
    ) / std

    normalized = normalized.astype(
        np.float32
    )

    # --------------------------------------------------------
    # Sanity check
    # --------------------------------------------------------

    values = normalized.to_numpy()

    if not np.isfinite(
        values
    ).all():

        raise ValueError(
            "Normalized QC matrix "
            "contains NaN or Inf."
        )

    return normalized


# ============================================================
# Convert QC DataFrame → PyTorch tensor
# ============================================================

def qc_to_tensor(
    qc
):
    """
    Convert normalized QC DataFrame
    into a float32 PyTorch tensor.
    """

    array = qc.to_numpy(
        dtype=np.float32
    )

    tensor = torch.from_numpy(
        array
    )

    return tensor