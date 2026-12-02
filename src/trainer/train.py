# src/trainer/train.py

import os
import csv
import random

import numpy as np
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
# Reproducibility
# ============================================================

def set_seed(seed=42):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(
            seed
        )


# ============================================================
# Trainer
# ============================================================

class Trainer:

    def __init__(
        self,
        model,
        criterion,
        optimizer,
        device,
        checkpoint_dir="checkpoints",
        history_path="outputs/training_history.csv",
        grad_clip=1.0
    ):

        self.model = model

        self.criterion = criterion

        self.optimizer = optimizer

        self.device = device

        self.grad_clip = grad_clip

        self.checkpoint_dir = (
            checkpoint_dir
        )

        self.history_path = (
            history_path
        )

        os.makedirs(
            self.checkpoint_dir,
            exist_ok=True
        )

        os.makedirs(
            os.path.dirname(
                self.history_path
            ),
            exist_ok=True
        )

        self.history = []

    # ========================================================
    # One training epoch
    # ========================================================

    def train_epoch(
        self,
        loader
    ):

        self.model.train()

        total_loss = 0.0

        total_samples = 0

        component_sums = {}

        for batch_idx, batch in enumerate(
            loader
        ):

            # ------------------------------------------------
            # Move data
            # ------------------------------------------------

            rna = batch[
                "rna"
            ].to(
                self.device,
                non_blocking=True
            )

            atac = batch[
                "atac"
            ].to(
                self.device,
                non_blocking=True
            )

            atac_target = batch[
                "atac_target"
            ].to(
                self.device,
                non_blocking=True
            )

            qc = batch[
                "qc"
            ].to(
                self.device,
                non_blocking=True
            )

            batch_size = rna.shape[0]

            # ------------------------------------------------
            # Clear gradients
            # ------------------------------------------------

            self.optimizer.zero_grad(
                set_to_none=True
            )

            # ------------------------------------------------
            # Forward
            # ------------------------------------------------

            outputs = self.model(
                rna,
                atac
            )

            # ------------------------------------------------
            # Loss
            # ------------------------------------------------

            loss, loss_dict = self.criterion(
                outputs,
                rna,
                atac_target,
                qc
            )

            # ------------------------------------------------
            # NaN / Inf protection
            # ------------------------------------------------

            if not torch.isfinite(
                loss
            ):

                raise RuntimeError(
                    f"Non-finite loss detected "
                    f"at batch {batch_idx}."
                )

            # ------------------------------------------------
            # Backward
            # ------------------------------------------------

            loss.backward()

            # ------------------------------------------------
            # Gradient clipping
            # ------------------------------------------------

            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.grad_clip
            )

            # ------------------------------------------------
            # Optimizer
            # ------------------------------------------------

            self.optimizer.step()

            # ------------------------------------------------
            # Accumulate
            # ------------------------------------------------

            total_loss += (
                loss.item()
                * batch_size
            )

            total_samples += (
                batch_size
            )

            for name, value in (
                loss_dict.items()
            ):

                if name not in component_sums:

                    component_sums[
                        name
                    ] = 0.0

                component_sums[
                    name
                ] += (
                    value.item()
                    * batch_size
                )

        # ====================================================
        # Epoch averages
        # ====================================================

        averages = {}

        averages[
            "total_loss"
        ] = (
            total_loss
            /
            total_samples
        )

        for name, value in (
            component_sums.items()
        ):

            averages[
                name
            ] = (
                value
                /
                total_samples
            )

        return averages

    # ========================================================
    # Validation epoch
    # ========================================================

    @torch.no_grad()
    def validate(
        self,
        loader
    ):

        self.model.eval()

        total_loss = 0.0

        total_samples = 0

        component_sums = {}

        for batch in loader:

            # ------------------------------------------------
            # Move data
            # ------------------------------------------------

            rna = batch[
                "rna"
            ].to(
                self.device,
                non_blocking=True
            )

            atac = batch[
                "atac"
            ].to(
                self.device,
                non_blocking=True
            )

            atac_target = batch[
                "atac_target"
            ].to(
                self.device,
                non_blocking=True
            )

            qc = batch[
                "qc"
            ].to(
                self.device,
                non_blocking=True
            )

            batch_size = rna.shape[0]

            # ------------------------------------------------
            # Forward
            # ------------------------------------------------

            outputs = self.model(
                rna,
                atac
            )

            # ------------------------------------------------
            # Loss
            # ------------------------------------------------

            loss, loss_dict = self.criterion(
                outputs,
                rna,
                atac_target,
                qc
            )

            if not torch.isfinite(
                loss
            ):

                raise RuntimeError(
                    "Non-finite validation loss detected."
                )

            # ------------------------------------------------
            # Accumulate
            # ------------------------------------------------

            total_loss += (
                loss.item()
                * batch_size
            )

            total_samples += (
                batch_size
            )

            for name, value in (
                loss_dict.items()
            ):

                if name not in component_sums:

                    component_sums[
                        name
                    ] = 0.0

                component_sums[
                    name
                ] += (
                    value.item()
                    * batch_size
                )

        # ====================================================
        # Epoch averages
        # ====================================================

        averages = {}

        averages[
            "total_loss"
        ] = (
            total_loss
            /
            total_samples
        )

        for name, value in (
            component_sums.items()
        ):

            averages[
                name
            ] = (
                value
                /
                total_samples
            )

        return averages

    # ========================================================
    # Checkpoint
    # ========================================================

    def save_checkpoint(
        self,
        epoch,
        train_loss,
        val_loss,
        filename
    ):

        path = os.path.join(
            self.checkpoint_dir,
            filename
        )

        torch.save(
            {
                "epoch": epoch,

                "model_state_dict":
                    self.model.state_dict(),

                "optimizer_state_dict":
                    self.optimizer.state_dict(),

                "train_loss":
                    train_loss,

                "val_loss":
                    val_loss,

                "history":
                    self.history
            },
            path
        )

        return path

    # ========================================================
    # History
    # ========================================================

    def save_history(self):

        if not self.history:

            return

        fieldnames = list(
            self.history[0].keys()
        )

        with open(
            self.history_path,
            "w",
            newline=""
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=fieldnames
            )

            writer.writeheader()

            writer.writerows(
                self.history
            )

    # ========================================================
    # Full training
    # ========================================================

    def fit(
        self,
        train_loader,
        val_loader,
        epochs=5,
        patience=10
    ):

        best_val_loss = float(
            "inf"
        )

        epochs_without_improvement = 0

        print()
        print("=" * 70)
        print("TRAINING")
        print("=" * 70)

        for epoch in range(
            1,
            epochs + 1
        ):

            print()
            print(
                f"Epoch {epoch}/{epochs}"
            )

            print(
                "-" * 70
            )

            # ------------------------------------------------
            # Train
            # ------------------------------------------------

            train_metrics = (
                self.train_epoch(
                    train_loader
                )
            )

            # ------------------------------------------------
            # Validation
            # ------------------------------------------------

            val_metrics = (
                self.validate(
                    val_loader
                )
            )

            # ------------------------------------------------
            # Print
            # ------------------------------------------------

            print(
                f"Train loss : "
                f"{train_metrics['total_loss']:.6f}"
            )

            print(
                f"Val loss   : "
                f"{val_metrics['total_loss']:.6f}"
            )

            print()
            print(
                "Train components:"
            )

            for name, value in (
                train_metrics.items()
            ):

                print(
                    f"  {name:24s}"
                    f"{value:.6f}"
                )

            print()
            print(
                "Validation components:"
            )

            for name, value in (
                val_metrics.items()
            ):

                print(
                    f"  {name:24s}"
                    f"{value:.6f}"
                )

            # ------------------------------------------------
            # History
            # ------------------------------------------------

            record = {
                "epoch": epoch,

                "train_total_loss":
                    train_metrics[
                        "total_loss"
                    ],

                "val_total_loss":
                    val_metrics[
                        "total_loss"
                    ]
            }

            for name, value in (
                train_metrics.items()
            ):

                record[
                    f"train_{name}"
                ] = value

            for name, value in (
                val_metrics.items()
            ):

                record[
                    f"val_{name}"
                ] = value

            self.history.append(
                record
            )

            self.save_history()

            # ------------------------------------------------
            # Last checkpoint
            # ------------------------------------------------

            self.save_checkpoint(
                epoch=epoch,

                train_loss=train_metrics[
                    "total_loss"
                ],

                val_loss=val_metrics[
                    "total_loss"
                ],

                filename="last_model.pt"
            )

            # ------------------------------------------------
            # Best checkpoint
            # ------------------------------------------------

            if (
                val_metrics[
                    "total_loss"
                ]
                <
                best_val_loss
            ):

                best_val_loss = (
                    val_metrics[
                        "total_loss"
                    ]
                )

                epochs_without_improvement = 0

                self.save_checkpoint(
                    epoch=epoch,

                    train_loss=train_metrics[
                        "total_loss"
                    ],

                    val_loss=val_metrics[
                        "total_loss"
                    ],

                    filename="best_model.pt"
                )

                print()
                print(
                    "✓ Best model saved."
                )

            else:

                epochs_without_improvement += 1

                print(
                    f"No improvement "
                    f"({epochs_without_improvement}/"
                    f"{patience})"
                )

            # ------------------------------------------------
            # Early stopping
            # ------------------------------------------------

            if (
                epochs_without_improvement
                >= patience
            ):

                print()
                print(
                    "Early stopping triggered."
                )

                break

        print()
        print("=" * 70)
        print("TRAINING COMPLETE")
        print("=" * 70)

        print(
            f"Best validation loss: "
            f"{best_val_loss:.6f}"
        )

        return self.history


# ============================================================
# Main
# ============================================================

def main():

    # --------------------------------------------------------
    # Seed
    # --------------------------------------------------------

    set_seed(42)

    # --------------------------------------------------------
    # Device
    # --------------------------------------------------------

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(
        f"Training device: {device}"
    )

    # --------------------------------------------------------
    # Data
    # --------------------------------------------------------

    (
        train_loader,
        val_loader,
        _
    ) = create_training_dataloaders(
        batch_size=32,
        num_workers=0
    )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    model = (
        NoiseAwareMultimodalVAETransformer(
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
    )

    model = model.to(
        device
    )

    # --------------------------------------------------------
    # Loss
    # --------------------------------------------------------

    criterion = TotalLoss(
        rna_weight=1.0,
        atac_weight=1.0,
        kl_weight=0.001,
        noise_weight=1.0,
        contrastive_weight=0.0,
        noise_magnitude_weight=0.001
    )

    # --------------------------------------------------------
    # Optimizer
    # --------------------------------------------------------

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-4,
        weight_decay=1e-5
    )

    # --------------------------------------------------------
    # Trainer
    # --------------------------------------------------------

    trainer = Trainer(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        checkpoint_dir="checkpoints",
        history_path=(
            "outputs/training_history.csv"
        ),
        grad_clip=1.0
    )

    # --------------------------------------------------------
    # Initial sanity run
    # --------------------------------------------------------

    trainer.fit(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=5,
        patience=5
    )


if __name__ == "__main__":
    main()