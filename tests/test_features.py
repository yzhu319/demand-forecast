import pandas as pd

from forecast.data import time_split
from forecast.features import NUM_COLS, add_lags


def _toy_series(n=40):
    return pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=n, freq="D"),
            "store_id": 1,
            "item_id": 1,
            "sales": range(n),
        }
    )


def test_lag_is_previous_value():
    df = add_lags(_toy_series(), lags=[1, 7])
    assert df["lag_1"].iloc[10] == df["sales"].iloc[9]
    assert df["lag_7"].iloc[10] == df["sales"].iloc[3]


def test_target_not_in_features():
    assert "sales" not in NUM_COLS


def test_split_is_chronological():
    df = _toy_series(200)
    train, val, test = time_split(df, val_days=20, test_days=20)
    assert train["date"].max() < val["date"].min()
    assert val["date"].max() < test["date"].min()
