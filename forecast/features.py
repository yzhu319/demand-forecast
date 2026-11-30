import pandas as pd

from forecast.config import LAGS, ROLL_WINDOWS

KEYS = ["store_id", "item_id"]
CAT_COLS = ["store_id", "item_id"]


def add_calendar(df: pd.DataFrame) -> pd.DataFrame:
    df["dow"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month
    df["is_weekend"] = (df["dow"] >= 5).astype(int)
    return df


def add_lags(df: pd.DataFrame, lags=LAGS) -> pd.DataFrame:
    g = df.groupby(KEYS)["sales"]
    for lag in lags:
        df[f"lag_{lag}"] = g.shift(lag)
    return df


def add_rolling(df: pd.DataFrame, windows=ROLL_WINDOWS) -> pd.DataFrame:
    g = df.groupby(KEYS)["sales"]
    for w in windows:
        df[f"roll_mean_{w}"] = g.transform(lambda s: s.rolling(w, min_periods=1).mean())
    return df


def add_level_encodings(df: pd.DataFrame) -> pd.DataFrame:
    """Average demand level per item and per store-item."""
    df["item_mean"] = df.groupby("item_id")["sales"].transform("mean")
    df["store_item_mean"] = df.groupby(KEYS)["sales"].transform("mean")
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = add_calendar(df)
    df = add_lags(df)
    df = add_rolling(df)
    df = add_level_encodings(df)
    df = df.dropna().reset_index(drop=True)
    return df


NUM_COLS = (
    ["dow", "month", "is_weekend", "on_promo", "price"]
    + [f"lag_{l}" for l in LAGS]
    + [f"roll_mean_{w}" for w in ROLL_WINDOWS]
    + ["item_mean", "store_item_mean"]
)
