import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from forecast.features import NUM_COLS


class SalesDataset(Dataset):
    def __init__(self, df: pd.DataFrame):
        self.store = torch.tensor(df["store_id"].astype("category").cat.codes.values, dtype=torch.long)
        self.item = torch.tensor(df["item_id"].astype("category").cat.codes.values, dtype=torch.long)
        self.x = torch.tensor(df[NUM_COLS].values, dtype=torch.float32)
        self.y = torch.tensor(np.log1p(df["sales"].values), dtype=torch.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.store[idx], self.item[idx], self.x[idx], self.y[idx]
