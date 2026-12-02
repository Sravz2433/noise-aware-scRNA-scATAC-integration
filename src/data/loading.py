"""Reading a paired Multiome dataset into RNA / ATAC count matrices.

Supported inputs
----------------
* .h5ad  (e.g. NeurIPS 2021 BMMC Multiome, GSE194122) with ``var['feature_types']``
         containing 'GEX' and 'ATAC'. Raw counts are read from ``layers['counts']``
         if present, otherwise from ``X``.
* .h5    (10x Genomics filtered_feature_bc_matrix.h5) with feature types
         'Gene Expression' and 'Peaks'.
* .gz of either (decompressed next to the original file once).
"""

import gzip
import shutil
from pathlib import Path

import anndata as ad
import pandas as pd
import scipy.sparse as sp

RNA_LABELS = {"GEX", "Gene Expression"}
ATAC_LABELS = {"ATAC", "Peaks"}


def _maybe_gunzip(path):
    path = Path(path)
    if path.suffix == ".gz":
        out = path.with_suffix("")
        if not out.exists():
            with gzip.open(path, "rb") as f_in, open(out, "wb") as f_out:
                shutil.copyfileobj(f_in, f_out)
        return out
    return path


def load_paired_adata(path):
    path = _maybe_gunzip(path)

    if path.suffix == ".h5ad":
        adata = ad.read_h5ad(path)
    elif path.suffix == ".h5":
        import scanpy as sc

        adata = sc.read_10x_h5(str(path), gex_only=False)
        adata.var_names_make_unique()
    else:
        raise ValueError(f"Unsupported file type: {path.suffix}")

    if "feature_types" not in adata.var.columns:
        raise ValueError("adata.var must contain a 'feature_types' column.")

    return adata


def split_modalities(adata, counts_layer="counts"):
    """Return (rna_csr, atac_csr, gene_names, peak_names, obs)."""
    ft = adata.var["feature_types"].astype(str)
    rna_mask = ft.isin(RNA_LABELS).values
    atac_mask = ft.isin(ATAC_LABELS).values

    if rna_mask.sum() == 0 or atac_mask.sum() == 0:
        raise ValueError(
            f"Could not find both modalities. Feature types present: "
            f"{sorted(set(ft))}"
        )

    source = adata.layers[counts_layer] if counts_layer in adata.layers else adata.X
    source = sp.csr_matrix(source)

    rna = source[:, rna_mask].tocsr()
    atac = source[:, atac_mask].tocsr()

    return (
        rna,
        atac,
        adata.var_names[rna_mask],
        adata.var_names[atac_mask],
        adata.obs.copy(),
    )


def attach_obs_tables(obs, tables):
    """Join extra per-cell tables (CSV) onto obs by cell barcode.

    tables: list of {path, index_col}. Example: 10x per_barcode_metrics.csv
    (index_col: barcode) or a CellTypist annotation CSV.
    """
    for t in tables or []:
        df = pd.read_csv(t["path"])
        df = df.set_index(t.get("index_col", df.columns[0]))
        df = df[~df.index.duplicated(keep="first")]
        obs = obs.join(df, how="left", rsuffix="_tbl")
    return obs


def subset_mask(obs, filters):
    """Boolean mask for cells matching {column: [allowed values]}."""
    import numpy as np

    mask = np.ones(len(obs), dtype=bool)
    for col, values in (filters or {}).items():
        if col not in obs.columns:
            raise KeyError(f"subset column '{col}' not found in obs.")
        allowed = [str(v) for v in values]
        mask &= obs[col].astype(str).isin(allowed).values
    return mask
