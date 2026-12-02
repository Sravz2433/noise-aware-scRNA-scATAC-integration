"""Per-cell quality-control (QC) variables used as the technical-noise signal.

QC variables are COMPUTED from the count matrices (so the pipeline works on any
dataset) and, optionally, extended with numeric columns already present in obs
(e.g. TSS enrichment, nucleosome signal, fraction of reads in peaks).
"""

import numpy as np
import pandas as pd
from scipy.stats import skew


def build_qc_table(rna, atac, rna_genes, obs, extra_columns=None, mito_prefix="MT-"):
    """rna: cells x genes counts, atac: cells x peaks BINARY (csr)."""
    rna_total = np.asarray(rna.sum(1)).ravel()
    n_genes = np.asarray((rna > 0).sum(1)).ravel()

    mito_idx = np.array(
        [i for i, g in enumerate(rna_genes) if str(g).upper().startswith(mito_prefix.upper())],
        dtype=int,
    )
    if len(mito_idx) > 0:
        mito_counts = np.asarray(rna[:, mito_idx].sum(1)).ravel()
    else:
        mito_counts = np.zeros(rna.shape[0])

    # ATAC is binarised, so total == number of accessible peaks detected.
    atac_peaks = np.asarray(atac.sum(1)).ravel()

    table = pd.DataFrame(
        {
            "rna_total_counts": rna_total,
            "rna_n_genes": n_genes,
            "rna_pct_mito": mito_counts / np.maximum(rna_total, 1),
            "atac_n_peaks": atac_peaks,
        },
        index=obs.index,
    )

    for col in extra_columns or []:
        if col not in obs.columns:
            print(f"[qc] extra column '{col}' not in obs - skipped")
            continue
        values = pd.to_numeric(obs[col], errors="coerce")
        if values.notna().sum() == 0:
            print(f"[qc] extra column '{col}' is not numeric - skipped")
            continue
        table[f"obs_{col}"] = values.fillna(values.median()).values

    # constant columns carry no information
    keep = [c for c in table.columns if table[c].std() > 0]
    dropped = sorted(set(table.columns) - set(keep))
    if dropped:
        print(f"[qc] dropped constant columns: {dropped}")
    return table[keep]


def drop_redundant(table, train_mask, threshold=0.98):
    """Drop columns almost perfectly correlated (Spearman) with an earlier one."""
    corr = table[train_mask].corr(method="spearman").abs()
    kept = []
    for c in table.columns:
        if all(corr.loc[c, k] <= threshold for k in kept):
            kept.append(c)
    dropped = sorted(set(table.columns) - set(kept))
    if dropped:
        print(f"[qc] dropped redundant columns (|rho|>{threshold}): {dropped}")
    return table[kept]


class QCNormalizer:
    """log1p heavily skewed non-negative columns, then z-score (fit on train only)."""

    def __init__(self, skew_threshold=1.5):
        self.skew_threshold = skew_threshold
        self.columns = []
        self.log_columns = []
        self.mean = {}
        self.std = {}

    def fit(self, table):
        self.columns = list(table.columns)
        self.log_columns = []
        for c in self.columns:
            col = table[c].values.astype(np.float64)
            if col.min() >= 0 and skew(col) > self.skew_threshold:
                self.log_columns.append(c)
                col = np.log1p(col)
            self.mean[c] = float(col.mean())
            self.std[c] = float(col.std() + 1e-8)
        return self

    def transform(self, table):
        out = np.zeros((len(table), len(self.columns)), dtype=np.float32)
        for j, c in enumerate(self.columns):
            col = table[c].values.astype(np.float64)
            if c in self.log_columns:
                col = np.log1p(col)
            out[:, j] = (col - self.mean[c]) / self.std[c]
        return out
