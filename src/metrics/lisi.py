# src/metrics/lisi.py

import os

import numpy as np
import pandas as pd

from sklearn.neighbors import NearestNeighbors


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
    "outputs/lisi"
)

N_NEIGHBORS = 30

MIN_CONFIDENCE = 0.80

MIN_CELLS_PER_TYPE = 5


# ============================================================
# Load data
# ============================================================

def load_data():

    print("=" * 70)
    print("MULTIMODAL INTEGRATION EVALUATION")
    print("=" * 70)

    latent = np.load(
        LATENT_PATH
    )

    labels = pd.read_csv(
        LABEL_PATH
    )

    integrated = latent[
        "integrated"
    ]

    z_bio = latent[
        "z_bio"
    ]

    z_noise = latent[
        "z_noise"
    ]

    cell_index = latent[
        "cell_index"
    ]

    print()
    print(
        "Integrated :",
        integrated.shape
    )

    print(
        "z_bio      :",
        z_bio.shape
    )

    print(
        "z_noise    :",
        z_noise.shape
    )

    print(
        "Labels     :",
        labels.shape
    )

    return (
        integrated,
        z_bio,
        z_noise,
        cell_index,
        labels
    )


# ============================================================
# Align
# ============================================================

def align_data(
    integrated,
    z_bio,
    z_noise,
    cell_index,
    labels
):

    required = [
        "cell_index",
        "cell_type",
        "prediction_confidence"
    ]

    for column in required:

        if column not in labels.columns:

            raise ValueError(
                f"Missing column: {column}"
            )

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
            f"{len(missing)} cells missing labels."
        )

    aligned = label_map.loc[
        cell_index
    ].copy()

    print()
    print(
        "Cell alignment verified."
    )

    return (
        integrated,
        z_bio,
        z_noise,
        aligned
    )


# ============================================================
# Filter labels
# ============================================================

def filter_data(
    integrated,
    z_bio,
    z_noise,
    labels
):

    confidence = (
        labels[
            "prediction_confidence"
        ]
        .to_numpy()
    )

    cell_types = (
        labels[
            "cell_type"
        ]
    )

    counts = (
        cell_types
        .value_counts()
    )

    valid_types = (
        counts[
            counts >= MIN_CELLS_PER_TYPE
        ]
        .index
    )

    mask = (
        (confidence >= MIN_CONFIDENCE)
        &
        cell_types.isin(
            valid_types
        ).to_numpy()
    )

    print()
    print("=" * 70)
    print("REFERENCE FILTERING")
    print("=" * 70)

    print(
        f"Total cells      : {len(mask):,}"
    )

    print(
        f"Cells retained   : {mask.sum():,}"
    )

    print(
        f"Cells removed    : {(~mask).sum():,}"
    )

    return (
        integrated[mask],
        z_bio[mask],
        z_noise[mask],
        labels.iloc[
            np.where(mask)[0]
        ].copy()
    )


# ============================================================
# LISI calculation
# ============================================================

def calculate_lisi(
    representation,
    labels,
    n_neighbors=30
):

    representation = np.asarray(
        representation,
        dtype=np.float32
    )

    labels = np.asarray(
        labels
    )

    n_cells = (
        representation.shape[0]
    )

    # --------------------------------------------------------
    # Nearest neighbors
    # --------------------------------------------------------

    nn = NearestNeighbors(
        n_neighbors=n_neighbors + 1,
        metric="euclidean"
    )

    nn.fit(
        representation
    )

    distances, indices = (
        nn.kneighbors(
            representation
        )
    )

    # Remove self-neighbor
    indices = indices[
        :,
        1:
    ]

    # --------------------------------------------------------
    # Per-cell LISI
    # --------------------------------------------------------

    lisi_values = []

    for i in range(n_cells):

        neighbor_labels = (
            labels[
                indices[i]
            ]
        )

        unique, counts = (
            np.unique(
                neighbor_labels,
                return_counts=True
            )
        )

        probabilities = (
            counts / counts.sum()
        )

        inverse_simpson = (
            1.0
            /
            np.sum(
                probabilities ** 2
            )
        )

        lisi_values.append(
            inverse_simpson
        )

    return np.asarray(
        lisi_values
    )


# ============================================================
# Evaluate representation
# ============================================================

def evaluate(
    representation,
    labels,
    name
):

    cell_types = (
        labels[
            "cell_type"
        ].to_numpy()
    )

    print()
    print("=" * 70)

    print(
        f"LISI: {name}"
    )

    print("=" * 70)

    lisi = calculate_lisi(
        representation,
        cell_types,
        n_neighbors=N_NEIGHBORS
    )

    result = {
        "representation":
            name,

        "n_cells":
            len(lisi),

        "n_cell_types":
            len(
                np.unique(
                    cell_types
                )
            ),

        "mean_lisi":
            np.mean(lisi),

        "median_lisi":
            np.median(lisi),

        "std_lisi":
            np.std(lisi),

        "min_lisi":
            np.min(lisi),

        "max_lisi":
            np.max(lisi)
    }

    print(
        f"Mean LISI   : "
        f"{result['mean_lisi']:.6f}"
    )

    print(
        f"Median LISI : "
        f"{result['median_lisi']:.6f}"
    )

    print(
        f"Std LISI    : "
        f"{result['std_lisi']:.6f}"
    )

    print(
        f"Min LISI    : "
        f"{result['min_lisi']:.6f}"
    )

    print(
        f"Max LISI    : "
        f"{result['max_lisi']:.6f}"
    )

    return result, lisi


# ============================================================
# Main
# ============================================================

def main():

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    (
        integrated,
        z_bio,
        z_noise,
        cell_index,
        labels
    ) = load_data()

    (
        integrated,
        z_bio,
        z_noise,
        labels
    ) = align_data(
        integrated,
        z_bio,
        z_noise,
        cell_index,
        labels
    )

    (
        integrated,
        z_bio,
        z_noise,
        labels
    ) = filter_data(
        integrated,
        z_bio,
        z_noise,
        labels
    )

    # --------------------------------------------------------
    # Calculate LISI
    # --------------------------------------------------------

    integrated_result, integrated_lisi = (
        evaluate(
            integrated,
            labels,
            "integrated"
        )
    )

    bio_result, bio_lisi = (
        evaluate(
            z_bio,
            labels,
            "z_bio"
        )
    )

    noise_result, noise_lisi = (
        evaluate(
            z_noise,
            labels,
            "z_noise"
        )
    )

    # --------------------------------------------------------
    # Save summary
    # --------------------------------------------------------

    summary = pd.DataFrame(
        [
            integrated_result,
            bio_result,
            noise_result
        ]
    )

    summary_path = os.path.join(
        OUTPUT_DIR,
        "lisi_summary.csv"
    )

    summary.to_csv(
        summary_path,
        index=False
    )

    # --------------------------------------------------------
    # Save per-cell LISI
    # --------------------------------------------------------

    per_cell = pd.DataFrame(
        {
            "cell_type":
                labels[
                    "cell_type"
                ].to_numpy(),

            "integrated_lisi":
                integrated_lisi,

            "z_bio_lisi":
                bio_lisi,

            "z_noise_lisi":
                noise_lisi
        }
    )

    per_cell_path = os.path.join(
        OUTPUT_DIR,
        "per_cell_lisi.csv"
    )

    per_cell.to_csv(
        per_cell_path,
        index=False
    )

    # --------------------------------------------------------
    # Final
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("LISI SUMMARY")
    print("=" * 70)

    print(
        summary.to_string(
            index=False
        )
    )

    print()
    print(
        "Saved:"
    )

    print(
        summary_path
    )

    print(
        per_cell_path
    )

    print()
    print("=" * 70)
    print(
        "LISI EVALUATION COMPLETE"
    )
    print("=" * 70)


if __name__ == "__main__":
    main()