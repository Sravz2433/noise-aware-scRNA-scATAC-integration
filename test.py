import torch

from src.training.data import (
    create_training_dataloaders
)

from src.models.multimodal_model import (
    NoiseAwareMultimodalVAETransformer
)

from src.losses.total_loss import (
    TotalLoss
)


# ============================================================
# Configuration
# ============================================================

BATCH_SIZE = 32

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# ============================================================
# Main
# ============================================================

def main():

    print("=" * 70)
    print("END-TO-END TRAINING STEP TEST")
    print("=" * 70)

    print(
        f"Device: {DEVICE}"
    )

    # ========================================================
    # Data
    # ========================================================

    (
        train_loader,
        _,
        _
    ) = create_training_dataloaders(
        batch_size=BATCH_SIZE
    )

    batch = next(
        iter(train_loader)
    )

    rna = batch[
        "rna"
    ].to(DEVICE)

    atac = batch[
        "atac"
    ].to(DEVICE)

    atac_target = batch[
        "atac_target"
    ].to(DEVICE)

    qc = batch[
        "qc"
    ].to(DEVICE)

    # ========================================================
    # Input checks
    # ========================================================

    print()
    print("INPUTS")
    print("-" * 70)

    print(
        "RNA          :",
        rna.shape
    )

    print(
        "ATAC LSI     :",
        atac.shape
    )

    print(
        "ATAC target  :",
        atac_target.shape
    )

    print(
        "QC target    :",
        qc.shape
    )

    # ========================================================
    # Model
    # ========================================================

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
    ).to(DEVICE)

    model.train()

    # ========================================================
    # Loss
    # ========================================================

    criterion = TotalLoss(
        rna_weight=1.0,
        atac_weight=1.0,
        kl_weight=0.001,
        noise_weight=1.0,
        contrastive_weight=0.0,
        noise_magnitude_weight=0.001
    )

    # ========================================================
    # Optimizer
    # ========================================================

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-4,
        weight_decay=1e-5
    )

    # ========================================================
    # Forward
    # ========================================================

    print()
    print("FORWARD PASS")
    print("-" * 70)

    optimizer.zero_grad(
        set_to_none=True
    )

    outputs = model(
        rna,
        atac
    )

    # ========================================================
    # Output shapes
    # ========================================================

    print()

    for name, value in outputs.items():

        if torch.is_tensor(value):

            print(
                f"{name:22s}: "
                f"{tuple(value.shape)}"
            )

    # ========================================================
    # Loss
    # ========================================================

    total_loss, loss_dict = criterion(
        outputs,
        rna,
        atac_target,
        qc
    )

    print()
    print("LOSSES")
    print("-" * 70)

    for name, value in loss_dict.items():

        print(
            f"{name:25s}: "
            f"{value.item():.6f}"
        )

    # ========================================================
    # Numerical check
    # ========================================================

    if not torch.isfinite(
        total_loss
    ):

        raise RuntimeError(
            "Total loss is NaN or Inf."
        )

    # ========================================================
    # Backpropagation
    # ========================================================

    print()
    print("BACKPROPAGATION")
    print("-" * 70)

    total_loss.backward()

    # ========================================================
    # Gradient check
    # ========================================================

    parameter_count = 0
    gradient_count = 0

    max_gradient = 0.0

    for name, parameter in (
        model.named_parameters()
    ):

        if not parameter.requires_grad:
            continue

        parameter_count += 1

        if parameter.grad is not None:

            gradient_count += 1

            gradient_value = (
                parameter.grad
                .detach()
                .abs()
                .max()
                .item()
            )

            max_gradient = max(
                max_gradient,
                gradient_value
            )

    print(
        "Trainable parameters :",
        parameter_count
    )

    print(
        "Parameters with grad :",
        gradient_count
    )

    print(
        "Maximum gradient     :",
        f"{max_gradient:.6e}"
    )

    if gradient_count == 0:

        raise RuntimeError(
            "No gradients were produced."
        )

    # ========================================================
    # Optimizer
    # ========================================================

    optimizer.step()

    print()
    print(
        "Optimizer step passed."
    )

    print()
    print("=" * 70)
    print(
        "END-TO-END TRAINING STEP PASSED"
    )
    print("=" * 70)


if __name__ == "__main__":
    main()