import numpy as np
import pandas as pd
import pytest
import torch

from forecast.config import HORIZON
from forecast.data import clean, complete_calendar, time_split
from forecast.dataset import SalesDataset, make_index
from forecast.features import NUM_COLS, add_lags, apply_level_encodings, build_features, fit_level_encodings
from forecast.model import DemandMLP, to_units


def _toy_series(n=80, store=1, item=1, start="2024-01-01"):
    rng = np.random.default_rng(store * 100 + item)
    return pd.DataFrame(
        {
            "date": pd.date_range(start, periods=n, freq="D"),
            "store_id": store,
            "item_id": item,
            "sales": rng.integers(5, 50, n).astype(float),
            "on_promo": 0,
            "price": 10.0,
        }
    )


def test_lag_is_value_k_days_earlier():
    df = add_lags(_toy_series(), lags=[7, 14])
    assert df["lag_7"].iloc[20] == df["sales"].iloc[13]
    assert df["lag_14"].iloc[20] == df["sales"].iloc[6]


def test_lags_shorter_than_horizon_are_rejected():
    with pytest.raises(ValueError):
        add_lags(_toy_series(), lags=[1, 7])


def test_lags_count_days_not_rows():
    df = _toy_series()
    gap_day = df["date"].iloc[30]
    df = complete_calendar(df[df["date"] != gap_day])
    df = add_lags(df, lags=[7])
    row = df[df["date"] == gap_day + pd.Timedelta(days=7)].iloc[0]
    # the gap day itself is missing, so its lag falls back to the last known day
    assert row["lag_7"] == df.loc[df["date"] == gap_day - pd.Timedelta(days=1), "sales"].iloc[0]
    row = df[df["date"] == gap_day + pd.Timedelta(days=8)].iloc[0]
    assert row["lag_7"] == df.loc[df["date"] == gap_day + pd.Timedelta(days=1), "sales"].iloc[0]


def test_no_feature_uses_sales_inside_the_horizon():
    """Changing sales on days t-HORIZON+1 .. t must not change any feature of day t."""
    base = _toy_series()
    t = 60
    changed = base.copy()
    changed.loc[t - HORIZON + 1 : t, "sales"] += 1000
    f_base = build_features(base).set_index("date")
    f_changed = build_features(changed).set_index("date")
    day = base["date"].iloc[t]
    feature_cols = [c for c in NUM_COLS if c in f_base.columns]
    pd.testing.assert_series_equal(f_base.loc[day, feature_cols], f_changed.loc[day, feature_cols])


def test_target_not_in_features():
    assert "sales" not in NUM_COLS


def test_split_is_chronological_with_exact_lengths():
    df = _toy_series(200)
    train, val, test = time_split(df, val_days=20, test_days=20)
    assert train["date"].max() < val["date"].min()
    assert val["date"].max() < test["date"].min()
    assert test["date"].nunique() == 20
    assert val["date"].nunique() == 20


def test_level_encodings_use_train_rows_only():
    df = _toy_series(100)
    train, _, test = time_split(df, val_days=20, test_days=20)
    enc = fit_level_encodings(train)
    out = apply_level_encodings(test, enc)
    assert np.isclose(out["item_mean"].iloc[0], train["sales"].mean())


def test_clean_keeps_promo_peaks_and_blanks_non_promo_spikes():
    df = _toy_series(100)
    df.loc[10, ["sales", "on_promo"]] = [900, 1]  # real promo peak
    df.loc[20, "sales"] = 900  # data-entry spike
    out = clean(df)
    assert out.loc[10, "sales"] == 900
    assert np.isnan(out.loc[20, "sales"])
    assert len(out) == len(df)


def test_clean_fills_price_by_promo_status():
    df = _toy_series(50)
    df.loc[df.index % 5 == 0, ["on_promo", "price"]] = [1, 8.0]
    df.loc[3, "price"] = np.nan
    df.loc[5, "price"] = np.nan  # a promo day
    out = clean(df)
    assert out.loc[3, "price"] == 10.0
    assert out.loc[5, "price"] == 8.0


def test_category_codes_are_stable_across_splits():
    a = pd.concat([_toy_series(10, store=s, item=i) for s in (1, 2, 3) for i in (1, 2)])
    store_index = make_index(a["store_id"])
    only_store_3 = a[a["store_id"] == 3].copy()
    for c in NUM_COLS:
        only_store_3[c] = 0.0
    ds = SalesDataset(only_store_3, store_index, make_index(a["item_id"]))
    assert set(ds.store.tolist()) == {store_index[3]}


def test_model_output_matches_target_shape_and_units_are_non_negative():
    model = DemandMLP(n_stores=2, n_items=3, n_num=len(NUM_COLS), emb_dim=4, hidden=8, dropout=0.0)
    b = 5
    out = model(torch.zeros(b, dtype=torch.long), torch.zeros(b, dtype=torch.long), torch.randn(b, len(NUM_COLS)))
    assert out.shape == (b,)
    assert (to_units(torch.tensor([-2.0, 0.0, 1.0])) >= 0).all()
