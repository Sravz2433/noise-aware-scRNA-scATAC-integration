"""Extract deterministic latent representations (z = mu) from a trained model."""

import numpy as np
import torch


@torch.no_grad()
def extract_latents(model, loader, device):
    model.eval()
    store = {"z_bio": [], "z_noise": [], "integrated": [], "mu": []}

    for batch in loader:
        out = model(
            batch["rna"].to(device),
            batch["atac_lsi"].to(device),
            deterministic=True,
        )
        for k in store:
            store[k].append(out[k].cpu().numpy())

    return {k: np.concatenate(v, axis=0) for k, v in store.items()}
