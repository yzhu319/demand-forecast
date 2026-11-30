import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from forecast.features import NUM_COLS


def make_index(values) -> dict:
    """Fixed id -> embedding-row mapping, shared by every split."""
    return {v: i for i, v in enumerate(sorted(pd.unique(values)))}


def encode(values: pd.Series, index: dict) -> np.ndarray:
    codes = values.map(index)
    if codes.isna().any():
        unseen = sorted(values[codes.isna()].unique())
        raise KeyError(f"ids not seen in training: {unseen}")
    return codes.astype(int).values


class SalesDataset(Dataset):
    def __init__(self, df: pd.DataFrame, store_index: dict, item_index: dict):
        self.store = torch.tensor(encode(df["store_id"], store_index), dtype=torch.long)
        self.item = torch.tensor(encode(df["item_id"], item_index), dtype=torch.long)
        self.x = torch.tensor(df[NUM_COLS].values, dtype=torch.float32)
        self.y = torch.tensor(np.log1p(df["sales"].values), dtype=torch.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.store[idx], self.item[idx], self.x[idx], self.y[idx]
