# src/dataset/qc.py

import numpy as np
import pandas as pd
import scanpy as sc


def calculate_rna_qc(rna):
    """
    Calculate RNA quality-control metrics.
    """

    rna = rna.copy()

    # Identify mitochondrial genes
    rna.var["mt"] = (
        rna.var_names
        .str.upper()
        .str.startswith("MT-")
    )

    # Calculate QC metrics
    sc.pp.calculate_qc_metrics(
        rna,
        qc_vars=["mt"],
        inplace=True
    )

    return rna


def calculate_atac_qc(atac):
    """
    Calculate basic ATAC quality-control metrics.
    """

    atac = atac.copy()

    X = atac.X

    # Total accessibility counts per cell
    atac.obs["atac_total_counts"] = np.asarray(
        X.sum(axis=1)
    ).ravel()

    # Number of accessible peaks per cell
    atac.obs["atac_peaks_detected"] = np.asarray(
        (X > 0).sum(axis=1)
    ).ravel()

    return atac


def load_barcode_metrics(path):
    """
    Load Cell Ranger ARC per-barcode metrics.
    """

    metrics = pd.read_csv(path)

    print("\n" + "=" * 60)
    print("10x BARCODE METRICS")
    print("=" * 60)

    print(f"Rows    : {metrics.shape[0]:,}")
    print(f"Columns : {metrics.shape[1]:,}")

    print("\nAvailable columns:")

    for column in metrics.columns:
        print(f"  - {column}")

    return metrics


def identify_barcode_column(metrics):
    """
    Identify the barcode column automatically.
    """

    candidates = [
        "barcode",
        "barcode_id",
        "cell_barcode",
        "cell_id"
    ]

    # Exact matches
    for column in candidates:

        if column in metrics.columns:
            return column

    # Partial match
    for column in metrics.columns:

        if "barcode" in column.lower():
            return column

    return None


def merge_barcode_metrics(
    rna,
    atac,
    metrics
):
    """
    Add Cell Ranger technical metrics
    to RNA and ATAC cell metadata.
    """

    rna = rna.copy()
    atac = atac.copy()
    metrics = metrics.copy()

    barcode_column = identify_barcode_column(
        metrics
    )

    if barcode_column is None:

        print(
            "\nWARNING: Barcode column "
            "could not be identified."
        )

        return rna, atac

    print(
        f"\nBarcode column: {barcode_column}"
    )

    metrics[barcode_column] = (
        metrics[barcode_column]
        .astype(str)
    )

    metrics = metrics.set_index(
        barcode_column
    )

    # Make sure the AnnData barcodes are strings
    rna_barcodes = rna.obs_names.astype(str)

    common_cells = (
        rna_barcodes
        .intersection(metrics.index)
    )

    print(
        f"Barcode metrics matched: "
        f"{len(common_cells):,}"
    )

    if len(common_cells) == 0:

        print(
            "WARNING: No barcode metrics matched."
        )

        return rna, atac

    # Add every available technical metric
    for column in metrics.columns:

        values = metrics[column].reindex(
            rna_barcodes
        )

        rna.obs[
            f"10x_{column}"
        ] = values.to_numpy()

        atac.obs[
            f"10x_{column}"
        ] = values.to_numpy()

    return rna, atac


def qc_summary(rna, atac):
    """
    Print basic QC summary.
    """

    print("\n" + "=" * 60)
    print("RNA QC SUMMARY")
    print("=" * 60)

    rna_columns = [
        "total_counts",
        "n_genes_by_counts",
        "pct_counts_mt"
    ]

    available_rna = [
        column
        for column in rna_columns
        if column in rna.obs.columns
    ]

    print(
        rna.obs[available_rna].describe()
    )

    print("\n" + "=" * 60)
    print("ATAC QC SUMMARY")
    print("=" * 60)

    atac_columns = [
        "atac_total_counts",
        "atac_peaks_detected"
    ]

    available_atac = [
        column
        for column in atac_columns
        if column in atac.obs.columns
    ]

    print(
        atac.obs[available_atac].describe()
    )


def filter_cells(
    rna,
    atac,
    min_genes=200,
    max_genes=None,
    max_mito=20,
    min_atac_peaks=500
):
    """
    Apply cell-level QC filtering.

    These thresholds are provisional and should
    be finalized after inspecting distributions.
    """

    rna_mask = (
        rna.obs["n_genes_by_counts"]
        >= min_genes
    )

    if max_genes is not None:

        rna_mask &= (
            rna.obs["n_genes_by_counts"]
            <= max_genes
        )

    rna_mask &= (
        rna.obs["pct_counts_mt"]
        <= max_mito
    )

    atac_mask = (
        atac.obs["atac_peaks_detected"]
        >= min_atac_peaks
    )

    combined_mask = (
        rna_mask &
        atac_mask
    )

    print("\n" + "=" * 60)
    print("CELL FILTERING")
    print("=" * 60)

    print(
        f"Cells before QC : {rna.n_obs:,}"
    )

    print(
        f"Cells after QC  : "
        f"{combined_mask.sum():,}"
    )

    print(
        f"Cells removed   : "
        f"{(~combined_mask).sum():,}"
    )

    rna = rna[combined_mask].copy()
    atac = atac[combined_mask].copy()

    return rna, atac