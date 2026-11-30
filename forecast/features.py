import numpy as np
import pandas as pd

from forecast.config import HORIZON, LAGS, ROLL_WINDOWS

KEYS = ["store_id", "item_id"]
CAT_COLS = ["store_id", "item_id"]


def add_calendar(df: pd.DataFrame) -> pd.DataFrame:
    """Calendar of the target day; known in advance."""
    dow = df["date"].dt.day_of_week
    for d in range(7):
        df[f"dow_{d}"] = (dow == d).astype(int)
    month = df["date"].dt.month
    df["month_sin"] = np.sin(2 * np.pi * (month - 1) / 12)
    df["month_cos"] = np.cos(2 * np.pi * (month - 1) / 12)
    return df


def _history(df: pd.DataFrame) -> pd.Series:
    """Sales usable as history: gaps forward-filled, so only past values are used."""
    return df.groupby(KEYS)["sales"].ffill()


def add_lags(df: pd.DataFrame, lags=LAGS, horizon: int = HORIZON) -> pd.DataFrame:
    """lag_k = sales k days before the target day. Requires one row per day per series."""
    if min(lags) < horizon:
        raise ValueError(f"lags {lags} must all be >= horizon {horizon}")
    hist = _history(df)
    g = hist.groupby([df[k] for k in KEYS])
    for lag in lags:
        df[f"lag_{lag}"] = g.shift(lag)
    return df


def add_rolling(df: pd.DataFrame, windows=ROLL_WINDOWS, horizon: int = HORIZON) -> pd.DataFrame:
    """Mean of the w days ending at t - horizon (never includes days the forecaster can't see)."""
    hist = _history(df)
    g = hist.groupby([df[k] for k in KEYS])
    for w in windows:
        df[f"roll_mean_{w}"] = g.transform(lambda s: s.shift(horizon).rolling(w, min_periods=w).mean())
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Row-local, causal features. Expects a complete daily calendar per series.

    Returns only rows that can be used as examples: a known target and full history.
    """
    df = df.copy()
    df = add_calendar(df)
    df = add_lags(df)
    df = add_rolling(df)
    needed = ["sales", "price", "on_promo"] + LAG_COLS + ROLL_COLS
    return df.dropna(subset=needed).reset_index(drop=True)


def fit_level_encodings(train: pd.DataFrame) -> dict:
    """Average demand per item and per store-item, learned from training rows only."""
    return {
        "item_mean": train.groupby("item_id")["sales"].mean(),
        "store_item_mean": train.groupby(KEYS)["sales"].mean(),
    }


def apply_level_encodings(df: pd.DataFrame, enc: dict) -> pd.DataFrame:
    df = df.copy()
    df["item_mean"] = df["item_id"].map(enc["item_mean"])
    df["store_item_mean"] = df.join(enc["store_item_mean"].rename("_sim"), on=KEYS)["_sim"]
    return df


CAL_COLS = [f"dow_{d}" for d in range(7)] + ["month_sin", "month_cos"]
LAG_COLS = [f"lag_{l}" for l in LAGS]
ROLL_COLS = [f"roll_mean_{w}" for w in ROLL_WINDOWS]
LEVEL_COLS = ["item_mean", "store_item_mean"]
NUM_COLS = CAL_COLS + ["on_promo", "price"] + LAG_COLS + ROLL_COLS + LEVEL_COLS
