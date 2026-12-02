# src/trainer/inference.py

import os
import numpy as np
import torch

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

CHECKPOINT = "checkpoints/best_model.pt"

OUTPUT_DIR = "outputs/latent"

BATCH_SIZE = 32


# ============================================================
# Load model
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
# Extract latent representations
# ============================================================

@torch.no_grad()
def extract_latents(
    model,
    loader
):

    z_bio_list = []
    z_noise_list = []
    z_list = []
    integrated_list = []
    qc_list = []
    cell_index_list = []

    for batch_idx, batch in enumerate(
        loader
    ):

        rna = batch[
            "rna"
        ].to(
            DEVICE
        )

        atac = batch[
            "atac"
        ].to(
            DEVICE
        )

        qc = batch[
            "qc"
        ]

        cell_index = batch[
            "cell_index"
        ]

        # ----------------------------------------------------
        # Forward
        # ----------------------------------------------------

        outputs = model(
            rna,
            atac
        )

        # ----------------------------------------------------
        # Store representations
        # ----------------------------------------------------

        z_bio_list.append(
            outputs[
                "z_bio"
            ].cpu().numpy()
        )

        z_noise_list.append(
            outputs[
                "z_noise"
            ].cpu().numpy()
        )

        z_list.append(
            outputs[
                "z"
            ].cpu().numpy()
        )

        integrated_list.append(
            outputs[
                "integrated"
            ].cpu().numpy()
        )

        qc_list.append(
            qc.numpy()
        )

        cell_index_list.append(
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

    z_bio = np.concatenate(
        z_bio_list,
        axis=0
    )

    z_noise = np.concatenate(
        z_noise_list,
        axis=0
    )

    z = np.concatenate(
        z_list,
        axis=0
    )

    integrated = np.concatenate(
        integrated_list,
        axis=0
    )

    qc = np.concatenate(
        qc_list,
        axis=0
    )

    cell_index = np.concatenate(
        cell_index_list,
        axis=0
    )

    return {
        "z_bio": z_bio,
        "z_noise": z_noise,
        "z": z,
        "integrated": integrated,
        "qc": qc,
        "cell_index": cell_index
    }


# ============================================================
# Save representations
# ============================================================

def save_latents(
    latents,
    output_path
):

    os.makedirs(
        os.path.dirname(
            output_path
        ),
        exist_ok=True
    )

    np.savez_compressed(
        output_path,
        **latents
    )

    print()
    print(
        f"Saved latent representations:"
    )

    print(
        output_path
    )


# ============================================================
# Main
# ============================================================

def main():

    print("=" * 70)
    print("NOISE-AWARE MODEL INFERENCE")
    print("=" * 70)

    print(
        f"Device: {DEVICE}"
    )

    # --------------------------------------------------------
    # Data
    # --------------------------------------------------------

    (
        _,
        _,
        test_loader
    ) = create_training_dataloaders(
        batch_size=BATCH_SIZE,
        num_workers=0
    )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    model = load_model()

    # --------------------------------------------------------
    # Extract
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("EXTRACTING TEST LATENTS")
    print("=" * 70)

    latents = extract_latents(
        model,
        test_loader
    )

    # --------------------------------------------------------
    # Shapes
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("LATENT REPRESENTATIONS")
    print("=" * 70)

    print(
        "z_bio       :",
        latents[
            "z_bio"
        ].shape
    )

    print(
        "z_noise     :",
        latents[
            "z_noise"
        ].shape
    )

    print(
        "z           :",
        latents[
            "z"
        ].shape
    )

    print(
        "integrated  :",
        latents[
            "integrated"
        ].shape
    )

    print(
        "QC          :",
        latents[
            "qc"
        ].shape
    )

    print(
        "Cell index  :",
        latents[
            "cell_index"
        ].shape
    )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    save_latents(
        latents,
        "outputs/latent/test_latents.npz"
    )

    print()
    print("=" * 70)
    print("INFERENCE COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()