"""PyTorch dataset over the processed arrays."""

from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from torch.utils.data import DataLoader, Dataset


class PairedDataset(Dataset):
    def __init__(self, data_dir, split):
        self.dir = Path(data_dir)
        meta = pd.read_csv(self.dir / "meta.csv")

        self.idx = np.where(meta["split"].values == split)[0]
        if len(self.idx) == 0:
            raise ValueError(f"No cells found for split '{split}'.")

        self.meta = meta.iloc[self.idx].reset_index(drop=True)
        self.rna = np.load(self.dir / "rna.npy", mmap_mode="r")
        self.atac_lsi = np.load(self.dir / "atac_lsi.npy", mmap_mode="r")
        self.qc_all = np.load(self.dir / "qc.npy")
        self.target = sp.load_npz(self.dir / "atac_target.npz").tocsr()

        self.qc = self.qc_all[self.idx]

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        j = self.idx[i]
        return {
            "rna": torch.from_numpy(np.array(self.rna[j], dtype=np.float32)),
            "atac_lsi": torch.from_numpy(np.array(self.atac_lsi[j], dtype=np.float32)),
            "atac_target": torch.from_numpy(
                self.target[j].toarray().ravel().astype(np.float32)
            ),
            "qc": torch.from_numpy(self.qc_all[j]),
        }


def make_loader(data_dir, split, batch_size, shuffle=False, num_workers=0):
    ds = PairedDataset(data_dir, split)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=False,
    )
    return ds, loader
