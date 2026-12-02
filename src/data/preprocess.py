"""Modality preprocessing. Every `fit` sees TRAINING cells only (no leakage)."""

import anndata as ad
import numpy as np
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD


def binarize(matrix):
    matrix = sp.csr_matrix(matrix)
    matrix.eliminate_zeros()
    matrix.data = np.ones_like(matrix.data, dtype=np.float32)
    return matrix


class RNAPreprocessor:
    """library-size normalise -> log1p -> HVG selection -> z-score -> clip."""

    def __init__(self, n_top_genes=2000, target_sum=1e4, clip=10.0):
        self.n_top_genes = n_top_genes
        self.target_sum = target_sum
        self.clip = clip

    def _lognorm(self, counts):
        counts = sp.csr_matrix(counts, dtype=np.float32)
        totals = np.asarray(counts.sum(1)).ravel()
        totals[totals == 0] = 1.0
        X = sp.csr_matrix(sp.diags(self.target_sum / totals) @ counts)
        X.data = np.log1p(X.data)
        return X

    def fit(self, counts, gene_names):
        import scanpy as sc

        X = self._lognorm(counts)
        tmp = ad.AnnData(X)
        n_top = min(self.n_top_genes, X.shape[1])
        sc.pp.highly_variable_genes(tmp, n_top_genes=n_top, flavor="seurat")
        self.gene_idx = np.where(tmp.var["highly_variable"].values)[0]
        self.gene_names = list(np.asarray(gene_names)[self.gene_idx])

        dense = X[:, self.gene_idx].toarray()
        self.mean = dense.mean(0)
        self.std = dense.std(0) + 1e-6
        return self

    def transform(self, counts):
        X = self._lognorm(counts)[:, self.gene_idx].toarray()
        X = (X - self.mean) / self.std
        return np.clip(X, -self.clip, self.clip).astype(np.float32)


class ATACPreprocessor:
    """Binary peaks -> TF-IDF -> LSI (encoder input) + peak subset (decoder target)."""

    def __init__(
        self,
        n_components=50,
        min_cells=10,
        n_target_peaks=30000,
        drop_first_component=False,
        seed=0,
    ):
        self.n_components = n_components
        self.min_cells = min_cells
        self.n_target_peaks = n_target_peaks
        self.drop_first_component = drop_first_component
        self.seed = seed

    def _tfidf(self, binary_kept):
        row_sum = np.asarray(binary_kept.sum(1)).ravel()
        row_sum[row_sum == 0] = 1.0
        tf = sp.diags(1.0 / row_sum) @ binary_kept
        X = sp.csr_matrix(tf @ sp.diags(self.idf))
        X.data = np.log1p(X.data * 1e4)
        return X

    def fit(self, binary, peak_names):
        n_cells = binary.shape[0]
        doc_freq = np.asarray(binary.sum(0)).ravel()

        self.keep = np.where(doc_freq >= self.min_cells)[0]
        if len(self.keep) == 0:
            raise ValueError("No peaks pass min_cells; lower atac.min_cells.")
        kept = binary[:, self.keep]
        df_kept = doc_freq[self.keep]

        self.idf = np.log1p(n_cells / (1.0 + df_kept))
        X = self._tfidf(kept)

        k = self.n_components + (1 if self.drop_first_component else 0)
        k = min(k, X.shape[1] - 1)
        self.svd = TruncatedSVD(n_components=k, random_state=self.seed).fit(X)

        Z = self.svd.transform(X)
        if self.drop_first_component:
            Z = Z[:, 1:]
        self.lsi_mean = Z.mean(0)
        self.lsi_std = Z.std(0) + 1e-6

        order = np.argsort(-df_kept)
        n_t = min(self.n_target_peaks, len(order))
        target_in_keep = np.sort(order[:n_t])
        self.target_idx = self.keep[target_in_keep]
        self.target_names = list(np.asarray(peak_names)[self.target_idx])
        return self

    def transform_lsi(self, binary):
        X = self._tfidf(binary[:, self.keep])
        Z = self.svd.transform(X)
        if self.drop_first_component:
            Z = Z[:, 1:]
        return ((Z - self.lsi_mean) / self.lsi_std).astype(np.float32)

    def transform_target(self, binary):
        return sp.csr_matrix(binary[:, self.target_idx], dtype=np.float32)
