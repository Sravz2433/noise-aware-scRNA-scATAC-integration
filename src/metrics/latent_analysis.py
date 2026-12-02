# src/metrics/latent_analysis.py

import os

import numpy as np
import pandas as pd

from scipy.stats import pearsonr

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score


# ============================================================
# Configuration
# ============================================================

LATENT_PATH = (
    "outputs/latent/test_latents.npz"
)

OUTPUT_DIR = (
    "outputs/latent_analysis"
)

N_SPLITS = 5

RANDOM_STATE = 42

VARIANCE_THRESHOLD = 1e-8


QC_NAMES = [
    "gex_raw_reads",
    "gex_mapped_reads",
    "gex_exonic_umis",
    "gex_umis_count",
    "gex_genes_count",
    "atac_raw_reads",
    "atac_lowmapq",
    "atac_dup_reads",
    "atac_chimeric_reads",
    "atac_mitochondrial_reads",
    "atac_fragments",
    "atac_TSS_fragments",
    "atac_peak_region_fragments",
    "atac_peak_region_cutsites"
]


# ============================================================
# Load
# ============================================================

def load_latents():

    data = np.load(
        LATENT_PATH
    )

    z_bio = data["z_bio"]
    z_noise = data["z_noise"]
    qc = data["qc"]

    print(
        f"z_bio   : {z_bio.shape}"
    )

    print(
        f"z_noise : {z_noise.shape}"
    )

    print(
        f"QC      : {qc.shape}"
    )

    return z_bio, z_noise, qc


# ============================================================
# Variance analysis
# ============================================================

def analyze_variance(
    latent,
    latent_name
):

    variances = np.var(
        latent,
        axis=0
    )

    records = []

    for i, variance in enumerate(
        variances
    ):

        records.append(
            {
                "latent_type":
                    latent_name,

                "latent_dimension":
                    i,

                "variance":
                    float(variance),

                "collapsed":
                    bool(
                        variance
                        < VARIANCE_THRESHOLD
                    )
            }
        )

    return pd.DataFrame(
        records
    )


# ============================================================
# Correlation analysis
# ============================================================

def calculate_correlations(
    latent,
    qc,
    latent_name
):

    records = []

    for latent_idx in range(
        latent.shape[1]
    ):

        latent_vector = (
            latent[:, latent_idx]
        )

        if np.std(
            latent_vector
        ) < VARIANCE_THRESHOLD:

            for qc_idx in range(
                qc.shape[1]
            ):

                records.append(
                    {
                        "latent_type":
                            latent_name,

                        "latent_dimension":
                            latent_idx,

                        "qc_feature":
                            QC_NAMES[qc_idx],

                        "correlation":
                            np.nan,

                        "abs_correlation":
                            np.nan,

                        "p_value":
                            np.nan,

                        "constant_latent":
                            True
                    }
                )

            continue

        for qc_idx in range(
            qc.shape[1]
        ):

            qc_vector = (
                qc[:, qc_idx]
            )

            if np.std(
                qc_vector
            ) < VARIANCE_THRESHOLD:

                r = np.nan
                p = np.nan

            else:

                r, p = pearsonr(
                    latent_vector,
                    qc_vector
                )

            records.append(
                {
                    "latent_type":
                        latent_name,

                    "latent_dimension":
                        latent_idx,

                    "qc_feature":
                        QC_NAMES[qc_idx],

                    "correlation":
                        r,

                    "abs_correlation":
                        (
                            abs(r)
                            if np.isfinite(r)
                            else np.nan
                        ),

                    "p_value":
                        p,

                    "constant_latent":
                        False
                }
            )

    return pd.DataFrame(
        records
    )


# ============================================================
# Cross-validated QC prediction
# ============================================================

def cross_validated_qc_r2(
    latent,
    qc,
    latent_name
):

    kfold = KFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    records = []

    for qc_idx in range(
        qc.shape[1]
    ):

        y = qc[:, qc_idx]

        if np.std(y) < VARIANCE_THRESHOLD:

            records.append(
                {
                    "latent_type":
                        latent_name,

                    "qc_feature":
                        QC_NAMES[qc_idx],

                    "mean_r2":
                        np.nan,

                    "std_r2":
                        np.nan
                }
            )

            continue

        fold_scores = []

        for train_idx, test_idx in kfold.split(
            latent
        ):

            X_train = (
                latent[train_idx]
            )

            X_test = (
                latent[test_idx]
            )

            y_train = (
                y[train_idx]
            )

            y_test = (
                y[test_idx]
            )

            model = LinearRegression()

            model.fit(
                X_train,
                y_train
            )

            prediction = model.predict(
                X_test
            )

            score = r2_score(
                y_test,
                prediction
            )

            fold_scores.append(
                score
            )

        records.append(
            {
                "latent_type":
                    latent_name,

                "qc_feature":
                    QC_NAMES[qc_idx],

                "mean_r2":
                    float(
                        np.mean(
                            fold_scores
                        )
                    ),

                "std_r2":
                    float(
                        np.std(
                            fold_scores
                        )
                    )
            }
        )

    return pd.DataFrame(
        records
    )


# ============================================================
# Main
# ============================================================

def main():

    print("=" * 70)
    print(
        "ROBUST LATENT DISENTANGLEMENT ANALYSIS"
    )
    print("=" * 70)

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Load
    # --------------------------------------------------------

    z_bio, z_noise, qc = (
        load_latents()
    )

    # --------------------------------------------------------
    # Correlations
    # --------------------------------------------------------

    print()
    print(
        "Calculating biological-QC correlations..."
    )

    bio_corr = calculate_correlations(
        z_bio,
        qc,
        "biological"
    )

    print(
        "Calculating noise-QC correlations..."
    )

    noise_corr = calculate_correlations(
        z_noise,
        qc,
        "noise"
    )

    correlations = pd.concat(
        [
            bio_corr,
            noise_corr
        ],
        ignore_index=True
    )

    correlations.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "latent_qc_correlations.csv"
        ),
        index=False
    )

    # --------------------------------------------------------
    # Variance
    # --------------------------------------------------------

    print()
    print(
        "Analyzing latent variance..."
    )

    bio_variance = analyze_variance(
        z_bio,
        "biological"
    )

    noise_variance = analyze_variance(
        z_noise,
        "noise"
    )

    variance = pd.concat(
        [
            bio_variance,
            noise_variance
        ],
        ignore_index=True
    )

    variance.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "latent_variance.csv"
        ),
        index=False
    )

    # --------------------------------------------------------
    # Cross-validation
    # --------------------------------------------------------

    print()
    print(
        "5-fold QC prediction from biological latent..."
    )

    bio_r2 = cross_validated_qc_r2(
        z_bio,
        qc,
        "biological"
    )

    print(
        "5-fold QC prediction from noise latent..."
    )

    noise_r2 = cross_validated_qc_r2(
        z_noise,
        qc,
        "noise"
    )

    r2_results = pd.concat(
        [
            bio_r2,
            noise_r2
        ],
        ignore_index=True
    )

    r2_results.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "cross_validated_qc_r2.csv"
        ),
        index=False
    )

    # ========================================================
    # Summary statistics
    # ========================================================

    bio_valid = bio_corr[
        "abs_correlation"
    ].dropna()

    noise_valid = noise_corr[
        "abs_correlation"
    ].dropna()

    bio_mean_corr = (
        bio_valid.mean()
    )

    noise_mean_corr = (
        noise_valid.mean()
    )

    bio_max_corr = (
        bio_valid.max()
    )

    noise_max_corr = (
        noise_valid.max()
    )

    qc_ratio = (
        noise_mean_corr
        /
        bio_mean_corr
    )

    bio_cv_r2 = bio_r2[
        "mean_r2"
    ].dropna()

    noise_cv_r2 = noise_r2[
        "mean_r2"
    ].dropna()

    bio_mean_r2 = (
        bio_cv_r2.mean()
    )

    noise_mean_r2 = (
        noise_cv_r2.mean()
    )

    bio_collapsed = int(
        bio_variance[
            "collapsed"
        ].sum()
    )

    noise_collapsed = int(
        noise_variance[
            "collapsed"
        ].sum()
    )

    # ========================================================
    # Summary table
    # ========================================================

    summary = pd.DataFrame(
        [
            {
                "metric":
                    "mean_abs_qc_correlation",

                "biological":
                    bio_mean_corr,

                "noise":
                    noise_mean_corr
            },

            {
                "metric":
                    "max_abs_qc_correlation",

                "biological":
                    bio_max_corr,

                "noise":
                    noise_max_corr
            },

            {
                "metric":
                    "noise_to_bio_qc_ratio",

                "biological":
                    1.0,

                "noise":
                    qc_ratio
            },

            {
                "metric":
                    "mean_5fold_qc_r2",

                "biological":
                    bio_mean_r2,

                "noise":
                    noise_mean_r2
            },

            {
                "metric":
                    "collapsed_dimensions",

                "biological":
                    bio_collapsed,

                "noise":
                    noise_collapsed
            }
        ]
    )

    summary.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "disentanglement_summary.csv"
        ),
        index=False
    )

    # ========================================================
    # Print results
    # ========================================================

    print()
    print("=" * 70)
    print(
        "DISENTANGLEMENT SUMMARY"
    )
    print("=" * 70)

    print()
    print(
        f"Mean |QC correlation|"
    )

    print(
        f"  Biological : "
        f"{bio_mean_corr:.6f}"
    )

    print(
        f"  Noise      : "
        f"{noise_mean_corr:.6f}"
    )

    print()
    print(
        f"Maximum |QC correlation|"
    )

    print(
        f"  Biological : "
        f"{bio_max_corr:.6f}"
    )

    print(
        f"  Noise      : "
        f"{noise_max_corr:.6f}"
    )

    print()
    print(
        f"Noise/Biological QC ratio : "
        f"{qc_ratio:.4f}x"
    )

    print()
    print(
        "5-fold cross-validated QC R²"
    )

    print(
        f"  Biological : "
        f"{bio_mean_r2:.6f}"
    )

    print(
        f"  Noise      : "
        f"{noise_mean_r2:.6f}"
    )

    print()
    print(
        "Collapsed latent dimensions"
    )

    print(
        f"  Biological : "
        f"{bio_collapsed}"
    )

    print(
        f"  Noise      : "
        f"{noise_collapsed}"
    )

    # ========================================================
    # Top associations
    # ========================================================

    print()
    print("=" * 70)
    print(
        "TOP NOISE-QC ASSOCIATIONS"
    )
    print("=" * 70)

    print(
        noise_corr
        .dropna(
            subset=[
                "abs_correlation"
            ]
        )
        .sort_values(
            "abs_correlation",
            ascending=False
        )
        .head(10)
        .to_string(
            index=False
        )
    )

    print()
    print("=" * 70)
    print(
        "TOP BIOLOGICAL-QC ASSOCIATIONS"
    )
    print("=" * 70)

    print(
        bio_corr
        .dropna(
            subset=[
                "abs_correlation"
            ]
        )
        .sort_values(
            "abs_correlation",
            ascending=False
        )
        .head(10)
        .to_string(
            index=False
        )
    )

    print()
    print("=" * 70)
    print(
        "ROBUST LATENT ANALYSIS COMPLETE"
    )
    print("=" * 70)

    print()
    print(
        "Results saved to:"
    )

    print(
        OUTPUT_DIR
    )


if __name__ == "__main__":
    main()