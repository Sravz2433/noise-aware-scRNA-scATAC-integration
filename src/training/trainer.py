"""Training loop with warm-up schedules, early stopping and best-checkpoint saving.

Schedules (linear ramp 0 -> 1 over `warmup_epochs`):
  * KL weight         - avoids posterior collapse early in training
  * gradient reversal - lets the encoder learn reconstruction before the
                        adversary starts pushing QC information out of z_bio

Model selection uses  val(recon_loss + qc_loss).  The adversarial and independence
terms are deliberately excluded: minimax losses oscillate and are a poor stopping
signal.
"""

from collections import defaultdict
from pathlib import Path

import pandas as pd
import torch

from ..utils import ensure_dir


class Trainer:
    def __init__(self, model, loss_fn, train_cfg, device, out_dir, run_config=None, data_info=None):
        self.model = model.to(device)
        self.loss_fn = loss_fn
        self.cfg = train_cfg
        self.device = device
        self.out_dir = ensure_dir(out_dir)
        self.run_config = run_config
        self.data_info = data_info

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=train_cfg.get("lr", 1e-4),
            weight_decay=train_cfg.get("weight_decay", 1e-5),
        )

    # ------------------------------------------------------------------
    def _to_device(self, batch):
        return {k: v.to(self.device) for k, v in batch.items()}

    def _run_epoch(self, loader, train, ramp):
        self.model.train(train)
        sums, n_total = defaultdict(float), 0
        grad_clip = self.cfg.get("grad_clip", 1.0)

        with torch.set_grad_enabled(train):
            for batch in loader:
                batch = self._to_device(batch)
                n = batch["rna"].shape[0]
                if train and n < 2:  # correlation / std need >= 2 cells
                    continue

                out = self.model(
                    batch["rna"],
                    batch["atac_lsi"],
                    deterministic=not train,
                    grl_lambda=ramp,
                )
                total, parts = self.loss_fn(out, batch, kl_scale=ramp)

                if train:
                    self.optimizer.zero_grad()
                    total.backward()
                    if grad_clip:
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), grad_clip)
                    self.optimizer.step()

                for k, v in parts.items():
                    sums[k] += v.item() * n
                n_total += n

        return {k: v / max(n_total, 1) for k, v in sums.items()}

    def _save(self, path, epoch):
        torch.save(
            {
                "model": self.model.state_dict(),
                "cfg": self.run_config,
                "data_info": self.data_info,
                "epoch": epoch,
            },
            path,
        )

    # ------------------------------------------------------------------
    def fit(self, train_loader, val_loader):
        epochs = self.cfg.get("epochs", 50)
        warmup = max(1, self.cfg.get("warmup_epochs", 5))
        patience = self.cfg.get("patience", 8)

        best, bad, history = float("inf"), 0, []

        for epoch in range(1, epochs + 1):
            ramp = min(1.0, epoch / warmup)
            tr = self._run_epoch(train_loader, True, ramp)
            va = self._run_epoch(val_loader, False, ramp)

            selection = va["recon_loss"] + va["qc_loss"]
            row = {"epoch": epoch, "ramp": ramp, "val_selection": selection}
            row.update({f"train_{k}": v for k, v in tr.items()})
            row.update({f"val_{k}": v for k, v in va.items()})
            history.append(row)

            improved = selection < best
            if improved:
                best, bad = selection, 0
                self._save(Path(self.out_dir) / "best.pt", epoch)
            else:
                bad += 1

            print(
                f"epoch {epoch:03d} | train {tr['total_loss']:.4f} | "
                f"val recon {va['recon_loss']:.4f} qc {va['qc_loss']:.4f} "
                f"adv {va['adv_loss']:.4f} | sel {selection:.4f}"
                f"{'  *best*' if improved else ''}"
            )

            pd.DataFrame(history).to_csv(Path(self.out_dir) / "history.csv", index=False)

            if bad >= patience:
                print(f"early stopping at epoch {epoch}")
                break

        ckpt = torch.load(Path(self.out_dir) / "best.pt", map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model"])
        return pd.DataFrame(history)
