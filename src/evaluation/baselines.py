"""Non-deep baseline: PCA(RNA) concatenated with the first LSI components of ATAC.

Fit on training cells only, then applied to test cells. This is the "do we even
need a neural model?" reference that every method should beat or match.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA


def baseline_embedding(data_dir, dim_each=32, seed=0, split="test"):
    d = Path(data_dir)
    meta = pd.read_csv(d / "meta.csv")
    rna = np.load(d / "rna.npy", mmap_mode="r")
    lsi = np.load(d / "atac_lsi.npy", mmap_mode="r")

    train_idx = np.where(meta["split"].values == "train")[0]
    eval_idx = np.where(meta["split"].values == split)[0]

    k = min(dim_each, rna.shape[1] - 1, len(train_idx) - 1)
    pca = PCA(n_components=k, random_state=seed).fit(np.asarray(rna[train_idx]))

    e_rna = pca.transform(np.asarray(rna[eval_idx]))
    e_lsi = np.asarray(lsi[eval_idx])[:, : min(dim_each, lsi.shape[1])]

    emb = np.concatenate([e_rna, e_lsi], axis=1)
    mu = np.concatenate(
        [pca.transform(np.asarray(rna[train_idx])), np.asarray(lsi[train_idx])[:, : e_lsi.shape[1]]],
        axis=1,
    )
    return (emb - mu.mean(0)) / (mu.std(0) + 1e-6)
