import torch
from torch import nn


class DemandMLP(nn.Module):
    """MLP over [store embedding, item embedding, numeric features] -> log1p(sales).

    Returns shape (B,), matching the target. The output is unconstrained during
    training; use ``to_units`` to get non-negative unit forecasts.
    """

    def __init__(self, n_stores: int, n_items: int, n_num: int, emb_dim: int, hidden: int, dropout: float):
        super().__init__()
        self.store_emb = nn.Embedding(n_stores, emb_dim)
        self.item_emb = nn.Embedding(n_items, emb_dim)
        self.net = nn.Sequential(
            nn.Linear(2 * emb_dim + n_num, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, store: torch.Tensor, item: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        h = torch.cat([self.store_emb(store), self.item_emb(item), x], dim=1)
        return self.net(h).squeeze(-1)


def to_units(log_pred: torch.Tensor) -> torch.Tensor:
    """log1p-scale prediction -> units sold, clamped at zero."""
    return torch.expm1(log_pred.clamp(min=0))
