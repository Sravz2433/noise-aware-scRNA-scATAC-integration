"""Evaluation metrics.

Three questions, three metric families:
  1. Is biology preserved?        ARI / NMI / cell-type ASW / kNN accuracy
  2. Are batch effects reduced?   iLISI / batch ASW (within cell types)
  3. How much QC information?     |corr| / cross-validated R^2, also WITHIN cell types

(3) within cell types matters: QC metrics partly reflect biology (cell types differ
in RNA content), so we also report QC predictability after removing per-cell-type
means. A good z_bio should score LOW here; a good z_noise HIGH.
"""

import numpy as np
import pandas as pd
import torch
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    r2_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors


# ---------------------------------------------------------------- biology
def bio_conservation(emb, labels, seed=0):
    labels = np.asarray(labels).astype(str)
    res = {"ARI": np.nan, "NMI": np.nan, "cell_type_ASW": np.nan, "kNN_acc": np.nan}
    classes = np.unique(labels)
    if len(classes) < 2 or len(emb) <= len(classes):
        return res

    km = KMeans(n_clusters=len(classes), n_init=10, random_state=seed).fit(emb)
    res["ARI"] = adjusted_rand_score(labels, km.labels_)
    res["NMI"] = normalized_mutual_info_score(labels, km.labels_)

    asw = silhouette_score(
        emb, labels, sample_size=min(5000, len(emb)), random_state=seed
    )
    res["cell_type_ASW"] = (asw + 1.0) / 2.0

    # kNN label accuracy on classes with >= 5 cells
    vals, counts = np.unique(labels, return_counts=True)
    keep = np.isin(labels, vals[counts >= 5])
    if len(np.unique(labels[keep])) >= 2:
        cv = StratifiedKFold(5, shuffle=True, random_state=seed)
        res["kNN_acc"] = cross_val_score(
            KNeighborsClassifier(15), emb[keep], labels[keep], cv=cv
        ).mean()
    return res


# ------------------------------------------------------------------ batch
def inverse_simpson_lisi(emb, labels, k=90):
    codes = pd.factorize(np.asarray(labels).astype(str))[0]
    n_labels = codes.max() + 1
    k = min(k, len(emb) - 1)
    nn = NearestNeighbors(n_neighbors=k + 1).fit(emb)
    _, ind = nn.kneighbors(emb)
    neigh = codes[ind[:, 1:]]
    p = np.stack([(neigh == l).mean(1) for l in range(n_labels)], axis=1)
    return 1.0 / (p ** 2).sum(1)


def batch_mixing(emb, batches, labels=None, k=90, seed=0):
    batches = np.asarray(batches).astype(str)
    res = {"iLISI": np.nan, "batch_ASW": np.nan}
    n_batches = len(np.unique(batches))
    if n_batches < 2:
        return res

    # normalised to [0, 1]: 0 = batches fully separated, 1 = perfectly mixed
    res["iLISI"] = (inverse_simpson_lisi(emb, batches, k).mean() - 1.0) / (n_batches - 1.0)

    groups = [np.ones(len(emb), dtype=bool)]
    if labels is not None:
        labels = np.asarray(labels).astype(str)
        groups = [labels == c for c in np.unique(labels)]

    scores = []
    for m in groups:
        if m.sum() >= 20 and len(np.unique(batches[m])) >= 2:
            s = silhouette_score(
                emb[m], batches[m], sample_size=min(2000, int(m.sum())), random_state=seed
            )
            scores.append(1.0 - abs(s))
    if scores:
        res["batch_ASW"] = float(np.mean(scores))
    return res


# --------------------------------------------------------------------- QC
def _demean_by_group(x, groups):
    x = x.copy()
    for g in np.unique(groups):
        m = groups == g
        x[m] = x[m] - x[m].mean(0)
    return x


def _standardise(x):
    return (x - x.mean(0)) / (x.std(0) + 1e-8)


def qc_association(latent, qc, groups=None, seed=0):
    X, Y = np.asarray(latent, dtype=np.float64), np.asarray(qc, dtype=np.float64)
    if groups is not None:
        X, Y = _demean_by_group(X, groups), _demean_by_group(Y, groups)
    Xs, Ys = _standardise(X), _standardise(Y)

    corr = np.abs(Xs.T @ Ys / len(Xs))
    pred = cross_val_predict(
        Ridge(alpha=1.0), Xs, Ys, cv=KFold(5, shuffle=True, random_state=seed)
    )
    return {
        "mean_abs_corr": float(corr.mean()),
        "max_abs_corr": float(corr.max()),
        "cv_r2": float(r2_score(Ys, pred, multioutput="uniform_average")),
    }


# ------------------------------------------------------------ combination
def evaluate_representations(reps, labels, batches, qc, seed=0, knn_k=90):
    """reps: {name: array [n_cells, dim]}. Returns a DataFrame, one row per representation."""
    rows = []
    for name, emb in reps.items():
        emb = np.asarray(emb)
        row = {"representation": name, "dim": emb.shape[1]}
        row.update(bio_conservation(emb, labels, seed))
        row.update(batch_mixing(emb, batches, labels, knn_k, seed))

        a = qc_association(emb, qc, None, seed)
        row.update({f"qc_{k}": v for k, v in a.items()})

        if labels is not None and len(np.unique(labels)) > 1:
            w = qc_association(emb, qc, np.asarray(labels).astype(str), seed)
            row.update({f"qc_within_celltype_{k}": v for k, v in w.items()})
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------- reconstruction
@torch.no_grad()
def reconstruction_metrics(model, loader, device, atac_auc_cells=500):
    """RNA: MSE + mean cell-wise Pearson.  ATAC: BCE + mean cell-wise AUROC."""
    model.eval()
    rna_se, atac_bce, n_cells, n_rna_feat, n_atac_feat = 0.0, 0.0, 0, 0, 0
    pearsons, aucs = [], []

    for batch in loader:
        rna = batch["rna"].to(device)
        out = model(rna, batch["atac_lsi"].to(device), deterministic=True)
        target = batch["atac_target"].to(device)

        rna_se += ((out["rna_recon"] - rna) ** 2).sum().item()
        atac_bce += torch.nn.functional.binary_cross_entropy_with_logits(
            out["atac_logits"], target, reduction="sum"
        ).item()
        n_cells += rna.shape[0]
        n_rna_feat, n_atac_feat = rna.shape[1], target.shape[1]

        a = out["rna_recon"] - out["rna_recon"].mean(1, keepdim=True)
        b = rna - rna.mean(1, keepdim=True)
        pearsons.append(
            ((a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1) + 1e-8)).cpu().numpy()
        )

        if len(aucs) < atac_auc_cells:
            probs = torch.sigmoid(out["atac_logits"]).cpu().numpy()
            tgt = target.cpu().numpy()
            for i in range(len(tgt)):
                if len(aucs) >= atac_auc_cells:
                    break
                if 0 < tgt[i].sum() < tgt.shape[1]:
                    aucs.append(roc_auc_score(tgt[i], probs[i]))

    return {
        "rna_mse": rna_se / (n_cells * n_rna_feat),
        "rna_cellwise_pearson": float(np.concatenate(pearsons).mean()),
        "atac_bce": atac_bce / (n_cells * n_atac_feat),
        "atac_cellwise_auroc": float(np.mean(aucs)) if aucs else float("nan"),
    }
