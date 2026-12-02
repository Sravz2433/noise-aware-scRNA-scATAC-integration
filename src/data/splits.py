"""Train / validation / test splits for paired cells (RNA and ATAC stay together)."""

import numpy as np
from sklearn.model_selection import train_test_split


def _safe_stratify(labels, min_count=2):
    if labels is None:
        return None
    labels = np.asarray(labels).astype(str)
    _, counts = np.unique(labels, return_counts=True)
    return labels if counts.min() >= min_count else None


def make_splits(
    obs,
    val_frac=0.15,
    test_frac=0.15,
    seed=42,
    stratify_col=None,
    holdout_col=None,
    holdout_values=None,
):
    """Return an array of 'train' / 'val' / 'test' strings, one per cell.

    * default: random split, stratified by `stratify_col` (e.g. batch).
    * holdout: all cells whose `holdout_col` value is in `holdout_values` become
      the test set (e.g. an unseen donor or site) - a much harder, more honest
      test of batch robustness. The rest is split into train / val.
    """
    n = len(obs)
    idx = np.arange(n)
    split = np.full(n, "train", dtype=object)

    strat = None
    if stratify_col and stratify_col in obs.columns:
        strat = obs[stratify_col].values

    if holdout_col:
        if holdout_col not in obs.columns:
            raise KeyError(f"holdout_col '{holdout_col}' not in obs.")
        held = obs[holdout_col].astype(str).isin([str(v) for v in holdout_values]).values
        if held.sum() == 0:
            raise ValueError("holdout_values matched no cells.")
        split[held] = "test"
        rest = idx[~held]
        s = _safe_stratify(strat[~held]) if strat is not None else None
        train_idx, val_idx = train_test_split(
            rest, test_size=val_frac / (1.0 - held.mean()), stratify=s, random_state=seed
        )
        split[val_idx] = "val"
        return split

    s = _safe_stratify(strat)
    train_idx, temp_idx = train_test_split(
        idx, test_size=val_frac + test_frac, stratify=s, random_state=seed
    )
    s2 = _safe_stratify(strat[temp_idx]) if strat is not None else None
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=test_frac / (val_frac + test_frac),
        stratify=s2,
        random_state=seed,
    )
    split[val_idx] = "val"
    split[test_idx] = "test"
    return split
