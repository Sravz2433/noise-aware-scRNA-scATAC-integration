# src/dataset/preprocess.py

import numpy as np
import scanpy as sc

from sklearn.decomposition import TruncatedSVD


# ============================================================
# RNA PREPROCESSING
# ============================================================

def fit_rna_preprocessing(
    rna_train,
    n_top_genes=2000,
    target_sum=10000
):
    """
    Fit RNA preprocessing using TRAINING DATA ONLY.

    Steps:
        1. Preserve raw counts
        2. Normalize library size
        3. Log1p transform
        4. Select highly variable genes

    Returns:
        hvg_names : list
            Names of selected highly variable genes.
    """

    rna_train = rna_train.copy()

    # --------------------------------------------------------
    # Preserve raw counts
    # --------------------------------------------------------

    rna_train.layers["counts"] = (
        rna_train.X.copy()
    )

    # --------------------------------------------------------
    # Library-size normalization
    # --------------------------------------------------------

    sc.pp.normalize_total(
        rna_train,
        target_sum=target_sum
    )

    # --------------------------------------------------------
    # Log transformation
    # --------------------------------------------------------

    sc.pp.log1p(
        rna_train
    )

    # --------------------------------------------------------
    # Highly variable genes
    # IMPORTANT:
    # HVGs are selected using TRAINING DATA ONLY.
    # --------------------------------------------------------

    sc.pp.highly_variable_genes(
        rna_train,
        n_top_genes=n_top_genes,
        flavor="seurat"
    )

    hvg_names = (
        rna_train.var_names[
            rna_train.var[
                "highly_variable"
            ]
        ].tolist()
    )

    print("\n" + "=" * 60)
    print("RNA PREPROCESSING FITTED")
    print("=" * 60)

    print(
        f"Input genes       : "
        f"{rna_train.n_vars:,}"
    )

    print(
        f"HVGs selected     : "
        f"{len(hvg_names):,}"
    )

    return hvg_names


def transform_rna(
    rna,
    hvg_names,
    target_sum=10000
):
    """
    Apply RNA preprocessing fitted on the
    training dataset.

    The same HVG list is applied to
    train / validation / test.
    """

    rna = rna.copy()

    # --------------------------------------------------------
    # Preserve raw counts
    # --------------------------------------------------------

    rna.layers["counts"] = (
        rna.X.copy()
    )

    # --------------------------------------------------------
    # Normalize
    # --------------------------------------------------------

    sc.pp.normalize_total(
        rna,
        target_sum=target_sum
    )

    # --------------------------------------------------------
    # Log transform
    # --------------------------------------------------------

    sc.pp.log1p(
        rna
    )

    # --------------------------------------------------------
    # Check HVGs
    # --------------------------------------------------------

    missing = [
        gene
        for gene in hvg_names
        if gene not in rna.var_names
    ]

    if missing:

        raise ValueError(
            f"{len(missing)} training HVGs "
            "are missing from this dataset."
        )

    # --------------------------------------------------------
    # Select training HVGs
    # --------------------------------------------------------

    rna = rna[
        :,
        hvg_names
    ].copy()

    return rna


# ============================================================
# ATAC TF-IDF
# ============================================================

def compute_tfidf(
    X,
    idf=None
):
    """
    Compute TF-IDF for a sparse ATAC matrix.

    Parameters
    ----------
    X : scipy sparse matrix
        ATAC peak count matrix.

    idf : numpy.ndarray or None
        If None, calculate IDF from X.
        If supplied, reuse training IDF.

    Returns
    -------
    tfidf : scipy.sparse.csr_matrix
    idf : numpy.ndarray
    """

    # --------------------------------------------------------
    # Force CSR format
    # --------------------------------------------------------

    X = X.tocsr().astype(
        np.float32
    )

    # --------------------------------------------------------
    # Term Frequency
    # --------------------------------------------------------

    cell_totals = np.asarray(
        X.sum(axis=1)
    ).ravel()

    # Prevent division by zero
    cell_totals[
        cell_totals == 0
    ] = 1.0

    tf = X.multiply(
        1.0 /
        cell_totals[:, None]
    )

    # --------------------------------------------------------
    # Inverse Document Frequency
    # --------------------------------------------------------

    if idf is None:

        peak_frequency = np.asarray(
            (X > 0).sum(axis=0)
        ).ravel()

        n_cells = X.shape[0]

        idf = np.log(
            1.0 +
            n_cells /
            (1.0 + peak_frequency)
        ).astype(
            np.float32
        )

    # --------------------------------------------------------
    # TF-IDF
    # --------------------------------------------------------

    tfidf = (
        tf.multiply(idf)
        .tocsr()
    )

    return tfidf, idf


# ============================================================
# ATAC PREPROCESSING
# ============================================================

def fit_atac_preprocessing(
    atac_train,
    min_cells=10,
    n_lsi_components=50
):
    """
    Fit ATAC preprocessing using TRAINING DATA ONLY.

    Steps:
        1. Preserve raw counts
        2. Filter rare peaks
        3. Calculate training IDF
        4. Calculate TF-IDF
        5. Fit TruncatedSVD / LSI

    Returns:
        dictionary containing:
            peak_names
            idf
            svd
    """

    atac_train = atac_train.copy()

    # --------------------------------------------------------
    # Preserve raw counts
    # --------------------------------------------------------

    atac_train.layers["counts"] = (
        atac_train.X.copy()
    )

    # --------------------------------------------------------
    # Peak frequency
    # --------------------------------------------------------

    peak_counts = np.asarray(
        (
            atac_train.X > 0
        ).sum(axis=0)
    ).ravel()

    # --------------------------------------------------------
    # Select peaks appearing in enough cells
    # --------------------------------------------------------

    selected_mask = (
        peak_counts >= min_cells
    )

    peak_names = (
        atac_train.var_names[
            selected_mask
        ].tolist()
    )

    # Apply selection
    atac_train = atac_train[
        :,
        selected_mask
    ].copy()

    print("\n" + "=" * 60)
    print("ATAC PREPROCESSING FITTED")
    print("=" * 60)

    print(
        f"Peaks before filtering : "
        f"{len(peak_counts):,}"
    )

    print(
        f"Peaks after filtering  : "
        f"{len(peak_names):,}"
    )

    # --------------------------------------------------------
    # TF-IDF using TRAINING DATA
    # --------------------------------------------------------

    tfidf, idf = compute_tfidf(
        atac_train.X
    )

    # Keep training TF-IDF
    atac_train.layers[
        "tfidf"
    ] = tfidf

    # --------------------------------------------------------
    # LSI / Truncated SVD
    # --------------------------------------------------------

    # Make sure requested components
    # are valid for the matrix.
    max_components = min(
        tfidf.shape[0] - 1,
        tfidf.shape[1] - 1
    )

    actual_components = min(
        n_lsi_components,
        max_components
    )

    if actual_components < 2:

        raise ValueError(
            "Not enough dimensions for LSI."
        )

    svd = TruncatedSVD(
        n_components=actual_components,
        random_state=42
    )

    svd.fit(
        tfidf
    )

    print(
        f"LSI components       : "
        f"{actual_components}"
    )

    print(
        f"TF-IDF matrix format  : "
        f"{type(tfidf).__name__}"
    )

    print(
        f"TF-IDF matrix shape   : "
        f"{tfidf.shape}"
    )

    return {
        "peak_names": peak_names,
        "idf": idf,
        "svd": svd
    }


# ============================================================
# ATAC TRANSFORMATION
# ============================================================

def transform_atac(
    atac,
    atac_params
):
    """
    Apply ATAC preprocessing fitted on
    the training dataset.

    Uses:
        - training peak list
        - training IDF
        - training SVD model
    """

    atac = atac.copy()

    # --------------------------------------------------------
    # Preserve raw counts
    # --------------------------------------------------------

    atac.layers["counts"] = (
        atac.X.copy()
    )

    # --------------------------------------------------------
    # Retrieve fitted parameters
    # --------------------------------------------------------

    peak_names = atac_params[
        "peak_names"
    ]

    idf = atac_params[
        "idf"
    ]

    svd = atac_params[
        "svd"
    ]

    # --------------------------------------------------------
    # Check missing peaks
    # --------------------------------------------------------

    missing = [
        peak
        for peak in peak_names
        if peak not in atac.var_names
    ]

    if missing:

        raise ValueError(
            f"{len(missing)} training peaks "
            "are missing from ATAC dataset."
        )

    # --------------------------------------------------------
    # Select exactly the training peaks
    # --------------------------------------------------------

    atac = atac[
        :,
        peak_names
    ].copy()

    # --------------------------------------------------------
    # Calculate TF-IDF using TRAINING IDF
    # --------------------------------------------------------

    tfidf, _ = compute_tfidf(
        atac.X,
        idf=idf
    )

    # --------------------------------------------------------
    # Store TF-IDF
    # --------------------------------------------------------

    atac.layers[
        "tfidf"
    ] = tfidf

    # --------------------------------------------------------
    # Apply TRAINING SVD
    # --------------------------------------------------------

    atac.obsm[
        "X_lsi"
    ] = svd.transform(
        tfidf
    ).astype(
        np.float32
    )

    # --------------------------------------------------------
    # Verification
    # --------------------------------------------------------

    print(
        f"ATAC transformed: "
        f"{atac.shape}"
    )

    print(
        f"LSI representation: "
        f"{atac.obsm['X_lsi'].shape}"
    )

    return atac