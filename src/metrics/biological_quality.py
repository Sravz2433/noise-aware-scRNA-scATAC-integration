# src/metrics/biological_quality.py

import os

import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    silhouette_score
)


# ============================================================
# Configuration
# ============================================================

LATENT_PATH = (
    "outputs/latent/test_latents.npz"
)

LABEL_PATH = (
    "outputs/annotations/test_cell_types.csv"
)

OUTPUT_DIR = (
    "outputs/biological_quality"
)

RANDOM_STATE = 42

MIN_CONFIDENCE = 0.80

MIN_CELLS_PER_TYPE = 5


# ============================================================
# Load data
# ============================================================

def load_data():

    print("=" * 70)
    print(
        "BIOLOGICAL REPRESENTATION EVALUATION"
    )
    print("=" * 70)

    latent = np.load(
        LATENT_PATH
    )

    labels = pd.read_csv(
        LABEL_PATH
    )

    z_bio = latent[
        "z_bio"
    ]

    z_noise = latent[
        "z_noise"
    ]

    z_integrated = latent[
        "integrated"
    ]

    cell_index = latent[
        "cell_index"
    ]

    print()
    print(
        "z_bio       :",
        z_bio.shape
    )

    print(
        "z_noise     :",
        z_noise.shape
    )

    print(
        "integrated  :",
        z_integrated.shape
    )

    print(
        "Labels      :",
        labels.shape
    )

    return (
        z_bio,
        z_noise,
        z_integrated,
        cell_index,
        labels
    )


# ============================================================
# Align labels
# ============================================================

def align_data(
    z_bio,
    z_noise,
    z_integrated,
    cell_index,
    labels
):

    # --------------------------------------------------------
    # Check required columns
    # --------------------------------------------------------

    required = [
        "cell_index",
        "barcode",
        "cell_type",
        "prediction_confidence"
    ]

    for column in required:

        if column not in labels.columns:

            raise ValueError(
                f"Missing column: {column}"
            )

    # --------------------------------------------------------
    # Map latent cell index → annotation
    # --------------------------------------------------------

    label_map = labels.set_index(
        "cell_index"
    )

    missing = [
        idx
        for idx in cell_index
        if idx not in label_map.index
    ]

    if missing:

        raise ValueError(
            f"{len(missing)} latent cells "
            "have no annotation."
        )

    aligned = label_map.loc[
        cell_index
    ].copy()

    # --------------------------------------------------------
    # Verify ordering
    # --------------------------------------------------------

    if not np.array_equal(
        aligned.index.to_numpy(),
        cell_index
    ):

        raise ValueError(
            "Cell ordering mismatch."
        )

    print()
    print(
        "Cell alignment verified."
    )

    return (
        z_bio,
        z_noise,
        z_integrated,
        aligned
    )


# ============================================================
# Filter low-confidence / rare labels
# ============================================================

def filter_labels(
    z_bio,
    z_noise,
    z_integrated,
    labels
):

    confidence = labels[
        "prediction_confidence"
    ].to_numpy()

    cell_types = labels[
        "cell_type"
    ]

    # --------------------------------------------------------
    # Confidence filter
    # --------------------------------------------------------

    confidence_mask = (
        confidence >= MIN_CONFIDENCE
    )

    # --------------------------------------------------------
    # Remove very rare cell types
    # --------------------------------------------------------

    counts = (
        cell_types
        .value_counts()
    )

    valid_types = counts[
        counts >= MIN_CELLS_PER_TYPE
    ].index

    type_mask = (
        cell_types
        .isin(valid_types)
        .to_numpy()
    )

    mask = (
        confidence_mask
        &
        type_mask
    )

    print()
    print("=" * 70)
    print(
        "REFERENCE LABEL FILTERING"
    )
    print("=" * 70)

    print(
        f"Total cells             : "
        f"{len(mask):,}"
    )

    print(
        f"Confidence threshold    : "
        f"{MIN_CONFIDENCE}"
    )

    print(
        f"Minimum cells/type      : "
        f"{MIN_CELLS_PER_TYPE}"
    )

    print(
        f"Cells retained          : "
        f"{mask.sum():,}"
    )

    print(
        f"Cells removed           : "
        f"{(~mask).sum():,}"
    )

    filtered_labels = (
        cell_types[
            mask
        ]
        .to_numpy()
    )

    return (
        z_bio[mask],
        z_noise[mask],
        z_integrated[mask],
        filtered_labels
    )


# ============================================================
# Evaluate representation
# ============================================================

def evaluate_representation(
    representation,
    labels,
    representation_name
):

    print()
    print("=" * 70)

    print(
        f"EVALUATING: {representation_name}"
    )

    print("=" * 70)

    # --------------------------------------------------------
    # Number of classes
    # --------------------------------------------------------

    unique_labels = np.unique(
        labels
    )

    n_classes = len(
        unique_labels
    )

    print(
        f"Cells       : "
        f"{len(labels):,}"
    )

    print(
        f"Cell types  : "
        f"{n_classes}"
    )

    # --------------------------------------------------------
    # Encode labels
    # --------------------------------------------------------

    label_to_int = {
        label: i
        for i, label in enumerate(
            unique_labels
        )
    }

    y_true = np.array(
        [
            label_to_int[x]
            for x in labels
        ]
    )

    # --------------------------------------------------------
    # KMeans
    # --------------------------------------------------------

    print()
    print(
        "Running KMeans..."
    )

    kmeans = KMeans(
        n_clusters=n_classes,
        random_state=RANDOM_STATE,
        n_init=20
    )

    y_pred = kmeans.fit_predict(
        representation
    )

    # --------------------------------------------------------
    # ARI
    # --------------------------------------------------------

    ari = adjusted_rand_score(
        y_true,
        y_pred
    )

    # --------------------------------------------------------
    # NMI
    # --------------------------------------------------------

    nmi = normalized_mutual_info_score(
        y_true,
        y_pred
    )

    # --------------------------------------------------------
    # Silhouette using reference labels
    # --------------------------------------------------------

    silhouette_reference = (
        silhouette_score(
            representation,
            y_true
        )
    )

    # --------------------------------------------------------
    # Silhouette using KMeans clusters
    # --------------------------------------------------------

    silhouette_cluster = (
        silhouette_score(
            representation,
            y_pred
        )
    )

    print()
    print(
        f"ARI                         : "
        f"{ari:.6f}"
    )

    print(
        f"NMI                         : "
        f"{nmi:.6f}"
    )

    print(
        f"Reference-label silhouette  : "
        f"{silhouette_reference:.6f}"
    )

    print(
        f"KMeans silhouette           : "
        f"{silhouette_cluster:.6f}"
    )

    return {
        "representation":
            representation_name,

        "n_cells":
            len(labels),

        "n_cell_types":
            n_classes,

        "ARI":
            ari,

        "NMI":
            nmi,

        "silhouette_reference":
            silhouette_reference,

        "silhouette_kmeans":
            silhouette_cluster
    }


# ============================================================
# Main
# ============================================================

def main():

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    (
        z_bio,
        z_noise,
        z_integrated,
        cell_index,
        labels
    ) = load_data()

    # --------------------------------------------------------
    # Alignment
    # --------------------------------------------------------

    (
        z_bio,
        z_noise,
        z_integrated,
        labels
    ) = align_data(
        z_bio,
        z_noise,
        z_integrated,
        cell_index,
        labels
    )

    # --------------------------------------------------------
    # Filtering
    # --------------------------------------------------------

    (
        z_bio,
        z_noise,
        z_integrated,
        labels
    ) = filter_labels(
        z_bio,
        z_noise,
        z_integrated,
        labels
    )

    # --------------------------------------------------------
    # Evaluate biological latent
    # --------------------------------------------------------

    bio_results = (
        evaluate_representation(
            z_bio,
            labels,
            "z_bio"
        )
    )

    # --------------------------------------------------------
    # Evaluate noise latent
    # --------------------------------------------------------

    noise_results = (
        evaluate_representation(
            z_noise,
            labels,
            "z_noise"
        )
    )

    # --------------------------------------------------------
    # Evaluate integrated latent
    # --------------------------------------------------------

    integrated_results = (
        evaluate_representation(
            z_integrated,
            labels,
            "integrated"
        )
    )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    results = pd.DataFrame(
        [
            bio_results,
            noise_results,
            integrated_results
        ]
    )

    output_path = os.path.join(
        OUTPUT_DIR,
        "biological_quality_results.csv"
    )

    results.to_csv(
        output_path,
        index=False
    )

    # --------------------------------------------------------
    # Print final table
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print(
        "BIOLOGICAL QUALITY SUMMARY"
    )
    print("=" * 70)

    print(
        results.to_string(
            index=False
        )
    )

    print()
    print(
        "Saved:"
    )

    print(
        output_path
    )

    print()
    print("=" * 70)
    print(
        "BIOLOGICAL EVALUATION COMPLETE"
    )
    print("=" * 70)


if __name__ == "__main__":
    main()