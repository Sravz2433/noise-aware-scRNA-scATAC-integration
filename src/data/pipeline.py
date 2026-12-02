"""End-to-end data preparation: raw Multiome file -> processed arrays on disk.

Order of operations (this order is what prevents leakage):
  1. load + subset cells
  2. split cells into train / val / test
  3. FIT every preprocessing step on train cells only
  4. TRANSFORM all cells and save
"""

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp

from ..utils import ensure_dir, save_json, set_seed
from .loading import attach_obs_tables, load_paired_adata, split_modalities, subset_mask
from .preprocess import ATACPreprocessor, RNAPreprocessor, binarize
from .qc import QCNormalizer, build_qc_table, drop_redundant
from .splits import make_splits


def prepare_dataset(cfg):
    d = cfg["data"]
    out = ensure_dir(d["processed_dir"])
    seed = d["split"].get("seed", 42)
    set_seed(seed)

    # ---------------------------------------------------------------- load
    adata = load_paired_adata(d["path"])
    adata.obs = attach_obs_tables(adata.obs, d.get("obs_tables"))

    mask = subset_mask(adata.obs, d.get("subset"))
    adata = adata[mask].copy()

    max_cells = d.get("max_cells")
    if max_cells and adata.n_obs > max_cells:
        rng = np.random.RandomState(seed)
        keep = np.sort(rng.choice(adata.n_obs, max_cells, replace=False))
        adata = adata[keep].copy()

    rna, atac, genes, peaks, obs = split_modalities(adata, d.get("counts_layer", "counts"))
    atac = binarize(atac)

    # drop empty cells (zero counts in either modality)
    ok = (np.asarray(rna.sum(1)).ravel() > 0) & (np.asarray(atac.sum(1)).ravel() > 0)
    rna, atac, obs = rna[ok], atac[ok], obs.loc[ok]
    print(f"[data] cells: {rna.shape[0]:,} | genes: {rna.shape[1]:,} | peaks: {atac.shape[1]:,}")

    # --------------------------------------------------------------- split
    s = d["split"]
    split = make_splits(
        obs,
        val_frac=s.get("val_frac", 0.15),
        test_frac=s.get("test_frac", 0.15),
        seed=seed,
        stratify_col=s.get("stratify_col"),
        holdout_col=s.get("holdout_col"),
        holdout_values=s.get("holdout_values"),
    )
    train = split == "train"
    print({k: int((split == k).sum()) for k in ["train", "val", "test"]})

    # ------------------------------------------------------------------ QC
    qc_table = build_qc_table(
        rna, atac, genes, obs, d.get("extra_qc_columns"), d.get("mito_prefix", "MT-")
    )
    qc_table = drop_redundant(qc_table, train)
    qc_norm = QCNormalizer().fit(qc_table[train])
    qc = qc_norm.transform(qc_table)
    print(f"[qc] using {len(qc_norm.columns)} QC variables: {qc_norm.columns}")

    # ------------------------------------------------------- fit on train
    rna_pre = RNAPreprocessor(**d.get("rna", {})).fit(rna[train], genes)
    atac_pre = ATACPreprocessor(**d.get("atac", {}), seed=seed).fit(atac[train], peaks)

    # ---------------------------------------------------- transform + save
    rna_x = rna_pre.transform(rna)
    atac_lsi = atac_pre.transform_lsi(atac)
    atac_target = atac_pre.transform_target(atac)

    batch_col, ct_col = d.get("batch_col"), d.get("cell_type_col")
    meta = pd.DataFrame(
        {
            "cell_id": obs.index.astype(str),
            "split": split,
            "batch": obs[batch_col].astype(str).values if batch_col in obs.columns else "all",
            # not "NA": pandas would read that string back as a missing value
            "cell_type": obs[ct_col].astype(str).values if ct_col in obs.columns else "unknown",
        }
    )

    np.save(out / "rna.npy", rna_x)
    np.save(out / "atac_lsi.npy", atac_lsi)
    np.save(out / "qc.npy", qc)
    sp.save_npz(out / "atac_target.npz", atac_target)
    meta.to_csv(out / "meta.csv", index=False)
    joblib.dump({"rna": rna_pre, "atac": atac_pre, "qc": qc_norm}, out / "preprocessors.joblib")

    info = {
        "rna_dim": int(rna_x.shape[1]),
        "lsi_dim": int(atac_lsi.shape[1]),
        "n_peaks": int(atac_target.shape[1]),
        "qc_dim": int(qc.shape[1]),
        "qc_columns": qc_norm.columns,
        "n_cells": int(rna_x.shape[0]),
    }
    save_json(info, out / "info.json")
    print(f"[data] saved to {out}")
    return info
