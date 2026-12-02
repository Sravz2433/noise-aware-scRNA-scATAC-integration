# src/metrics/reconstruction.py

import os

import numpy as np
import pandas as pd
import torch

from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.training.data import (
    create_training_dataloaders
)

from src.models.multimodal_model import (
    NoiseAwareMultimodalVAETransformer
)


# ============================================================
# Configuration
# ============================================================

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

CHECKPOINT = (
    "checkpoints/best_model.pt"
)

OUTPUT_DIR = (
    "outputs/reconstruction"
)

BATCH_SIZE = 32


# ============================================================
# Model
# ============================================================

def load_model():

    model = NoiseAwareMultimodalVAETransformer(
        rna_input_dim=2000,
        atac_input_dim=50,
        modality_dim=256,
        latent_dim=64,
        biological_dim=32,
        noise_dim=32,
        qc_dim=14,
        num_heads=8,
        num_transformer_layers=2,
        transformer_ff_dim=512,
        atac_output_dim=111649,
        dropout=0.1
    )

    model = model.to(
        DEVICE
    )

    checkpoint = torch.load(
        CHECKPOINT,
        map_location=DEVICE
    )

    model.load_state_dict(
        checkpoint[
            "model_state_dict"
        ]
    )

    model.eval()

    print()
    print("=" * 70)
    print("MODEL LOADED")
    print("=" * 70)

    print(
        f"Checkpoint : {CHECKPOINT}"
    )

    print(
        f"Epoch      : "
        f"{checkpoint.get('epoch', 'unknown')}"
    )

    print(
        f"Val loss   : "
        f"{checkpoint.get('val_loss', 'unknown')}"
    )

    return model


# ============================================================
# Safe correlation
# ============================================================

def safe_pearson(
    x,
    y
):

    x = np.asarray(
        x,
        dtype=np.float64
    )

    y = np.asarray(
        y,
        dtype=np.float64
    )

    if (
        np.std(x) == 0
        or
        np.std(y) == 0
    ):

        return np.nan

    return pearsonr(
        x,
        y
    )[0]


def safe_spearman(
    x,
    y
):

    x = np.asarray(
        x,
        dtype=np.float64
    )

    y = np.asarray(
        y,
        dtype=np.float64
    )

    if (
        np.std(x) == 0
        or
        np.std(y) == 0
    ):

        return np.nan

    return spearmanr(
        x,
        y
    )[0]


# ============================================================
# Extract reconstructions
# ============================================================

@torch.no_grad()
def extract_reconstructions(
    model,
    loader
):

    rna_targets = []
    rna_predictions = []

    atac_targets = []
    atac_predictions = []

    cell_indices = []

    print()
    print("=" * 70)
    print("RUNNING TEST INFERENCE")
    print("=" * 70)

    for batch_idx, batch in enumerate(
        loader
    ):

        # ----------------------------------------------------
        # Inputs
        # ----------------------------------------------------

        rna = batch[
            "rna"
        ].to(
            DEVICE
        )

        atac_lsi = batch[
            "atac"
        ].to(
            DEVICE
        )

        # ----------------------------------------------------
        # Targets
        # ----------------------------------------------------

        atac_target = batch[
            "atac_target"
        ].to(
            DEVICE
        )

        cell_index = batch[
            "cell_index"
        ]

        # ----------------------------------------------------
        # Forward
        # ----------------------------------------------------

        outputs = model(
            rna,
            atac_lsi
        )

        # ----------------------------------------------------
        # Store RNA
        # ----------------------------------------------------

        rna_reconstruction = (
            outputs[
                "rna_reconstruction"
            ]
        )

        rna_targets.append(
            rna.cpu().numpy()
        )

        rna_predictions.append(
            rna_reconstruction.cpu().numpy()
        )

        # ----------------------------------------------------
        # Store ATAC
        # ----------------------------------------------------

        atac_reconstruction = (
            outputs[
                "atac_reconstruction"
            ]
        )

        atac_targets.append(
            atac_target.cpu().numpy()
        )

        atac_predictions.append(
            atac_reconstruction.cpu().numpy()
        )

        cell_indices.append(
            cell_index.numpy()
        )

        if (
            batch_idx + 1
        ) % 10 == 0:

            print(
                f"Processed batches: "
                f"{batch_idx + 1}"
            )

    # ========================================================
    # Concatenate
    # ========================================================

    rna_targets = np.concatenate(
        rna_targets,
        axis=0
    )

    rna_predictions = np.concatenate(
        rna_predictions,
        axis=0
    )

    atac_targets = np.concatenate(
        atac_targets,
        axis=0
    )

    atac_predictions = np.concatenate(
        atac_predictions,
        axis=0
    )

    cell_indices = np.concatenate(
        cell_indices,
        axis=0
    )

    print()
    print(
        "RNA target          :",
        rna_targets.shape
    )

    print(
        "RNA reconstruction  :",
        rna_predictions.shape
    )

    print(
        "ATAC target         :",
        atac_targets.shape
    )

    print(
        "ATAC reconstruction :",
        atac_predictions.shape
    )

    return {
        "rna_target":
            rna_targets,

        "rna_prediction":
            rna_predictions,

        "atac_target":
            atac_targets,

        "atac_prediction":
            atac_predictions,

        "cell_index":
            cell_indices
    }


# ============================================================
# RNA metrics
# ============================================================

def evaluate_rna(
    target,
    prediction
):

    print()
    print("=" * 70)
    print("RNA RECONSTRUCTION")
    print("=" * 70)

    target_flat = (
        target.ravel()
    )

    prediction_flat = (
        prediction.ravel()
    )

    mse = mean_squared_error(
        target_flat,
        prediction_flat
    )

    mae = mean_absolute_error(
        target_flat,
        prediction_flat
    )

    pearson = safe_pearson(
        target_flat,
        prediction_flat
    )

    spearman = safe_spearman(
        target_flat,
        prediction_flat
    )

    # --------------------------------------------------------
    # Per-cell Pearson
    # --------------------------------------------------------

    cell_correlations = []

    for i in range(
        target.shape[0]
    ):

        r = safe_pearson(
            target[i],
            prediction[i]
        )

        if not np.isnan(r):

            cell_correlations.append(
                r
            )

    mean_cell_pearson = (
        np.mean(
            cell_correlations
        )
        if cell_correlations
        else np.nan
    )

    print(
        f"MSE                  : "
        f"{mse:.6f}"
    )

    print(
        f"MAE                  : "
        f"{mae:.6f}"
    )

    print(
        f"Global Pearson       : "
        f"{pearson:.6f}"
    )

    print(
        f"Global Spearman      : "
        f"{spearman:.6f}"
    )

    print(
        f"Mean cell Pearson    : "
        f"{mean_cell_pearson:.6f}"
    )

    return {
        "modality":
            "RNA",

        "MSE":
            mse,

        "MAE":
            mae,

        "Pearson":
            pearson,

        "Spearman":
            spearman,

        "Mean_Cell_Pearson":
            mean_cell_pearson
    }


# ============================================================
# ATAC metrics
# ============================================================

def evaluate_atac(
    target,
    prediction
):

    print()
    print("=" * 70)
    print("ATAC RECONSTRUCTION")
    print("=" * 70)

    target_flat = (
        target.ravel()
    )

    prediction_flat = (
        prediction.ravel()
    )

    mse = mean_squared_error(
        target_flat,
        prediction_flat
    )

    mae = mean_absolute_error(
        target_flat,
        prediction_flat
    )

    pearson = safe_pearson(
        target_flat,
        prediction_flat
    )

    spearman = safe_spearman(
        target_flat,
        prediction_flat
    )

    # --------------------------------------------------------
    # Per-cell Pearson
    # --------------------------------------------------------

    cell_correlations = []

    for i in range(
        target.shape[0]
    ):

        r = safe_pearson(
            target[i],
            prediction[i]
        )

        if not np.isnan(r):

            cell_correlations.append(
                r
            )

    mean_cell_pearson = (
        np.mean(
            cell_correlations
        )
        if cell_correlations
        else np.nan
    )

    # --------------------------------------------------------
    # Peak detection
    # --------------------------------------------------------

    target_detected = (
        target > 0
    )

    prediction_detected = (
        prediction > 0
    )

    target_nonzero_fraction = (
        target_detected.mean()
    )

    prediction_nonzero_fraction = (
        prediction_detected.mean()
    )

    # --------------------------------------------------------
    # Correlation on detected target peaks
    # --------------------------------------------------------

    detected_mask = (
        target > 0
    )

    if detected_mask.any():

        detected_target = (
            target[
                detected_mask
            ]
        )

        detected_prediction = (
            prediction[
                detected_mask
            ]
        )

        detected_pearson = safe_pearson(
            detected_target,
            detected_prediction
        )

        detected_spearman = safe_spearman(
            detected_target,
            detected_prediction
        )

    else:

        detected_pearson = np.nan
        detected_spearman = np.nan

    print(
        f"MSE                  : "
        f"{mse:.6f}"
    )

    print(
        f"MAE                  : "
        f"{mae:.6f}"
    )

    print(
        f"Global Pearson       : "
        f"{pearson:.6f}"
    )

    print(
        f"Global Spearman      : "
        f"{spearman:.6f}"
    )

    print(
        f"Mean cell Pearson    : "
        f"{mean_cell_pearson:.6f}"
    )

    print(
        f"Target nonzero frac  : "
        f"{target_nonzero_fraction:.6f}"
    )

    print(
        f"Pred nonzero frac    : "
        f"{prediction_nonzero_fraction:.6f}"
    )

    print(
        f"Detected-peak Pearson: "
        f"{detected_pearson:.6f}"
    )

    print(
        f"Detected-peak Spearman: "
        f"{detected_spearman:.6f}"
    )

    return {
        "modality":
            "ATAC",

        "MSE":
            mse,

        "MAE":
            mae,

        "Pearson":
            pearson,

        "Spearman":
            spearman,

        "Mean_Cell_Pearson":
            mean_cell_pearson,

        "Target_Nonzero_Fraction":
            target_nonzero_fraction,

        "Prediction_Nonzero_Fraction":
            prediction_nonzero_fraction,

        "Detected_Peak_Pearson":
            detected_pearson,

        "Detected_Peak_Spearman":
            detected_spearman
    }


# ============================================================
# Main
# ============================================================

def main():

    print("=" * 70)
    print("NOISE-AWARE VAE-TRANSFORMER")
    print("HELD-OUT RECONSTRUCTION EVALUATION")
    print("=" * 70)

    print()
    print(
        f"Device: {DEVICE}"
    )

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    # ========================================================
    # Load test dataloader
    # ========================================================

    print()
    print(
        "Loading test data..."
    )

    (
        _,
        _,
        test_loader
    ) = create_training_dataloaders(
        batch_size=BATCH_SIZE,
        num_workers=0
    )

    print(
        f"Test batches: "
        f"{len(test_loader)}"
    )

    # ========================================================
    # Load model
    # ========================================================

    model = load_model()

    # ========================================================
    # Inference
    # ========================================================

    results = extract_reconstructions(
        model,
        test_loader
    )

    # ========================================================
    # RNA
    # ========================================================

    rna_results = evaluate_rna(
        results[
            "rna_target"
        ],
        results[
            "rna_prediction"
        ]
    )

    # ========================================================
    # ATAC
    # ========================================================

    atac_results = evaluate_atac(
        results[
            "atac_target"
        ],
        results[
            "atac_prediction"
        ]
    )

    # ========================================================
    # Summary
    # ========================================================

    summary = pd.DataFrame(
        [
            rna_results,
            atac_results
        ]
    )

    summary_path = os.path.join(
        OUTPUT_DIR,
        "reconstruction_summary.csv"
    )

    summary.to_csv(
        summary_path,
        index=False
    )

    # ========================================================
    # Save raw reconstruction arrays
    # ========================================================

    arrays_path = os.path.join(
        OUTPUT_DIR,
        "test_reconstructions.npz"
    )

    np.savez_compressed(
        arrays_path,
        rna_target=results[
            "rna_target"
        ],
        rna_prediction=results[
            "rna_prediction"
        ],
        atac_target=results[
            "atac_target"
        ],
        atac_prediction=results[
            "atac_prediction"
        ],
        cell_index=results[
            "cell_index"
        ]
    )

    # ========================================================
    # Final summary
    # ========================================================

    print()
    print("=" * 70)
    print("RECONSTRUCTION SUMMARY")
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
        arrays_path
    )

    print()
    print("=" * 70)
    print(
        "RECONSTRUCTION EVALUATION COMPLETE"
    )
    print("=" * 70)


if __name__ == "__main__":
    main()
    