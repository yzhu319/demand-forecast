import pandas as pd

from forecast.config import DATA_PATH, SPIKE_Z, TEST_DAYS, VAL_DAYS

KEYS = ["store_id", "item_id"]


def load_sales(path: str = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"])
    df = df.sort_values(KEYS + ["date"]).reset_index(drop=True)
    return df


def split_dates(df: pd.DataFrame, val_days: int = VAL_DAYS, test_days: int = TEST_DAYS):
    """First day of the validation and test windows; each window is exactly that many days."""
    max_date = df["date"].max()
    test_start = max_date - pd.Timedelta(days=test_days - 1)
    val_start = test_start - pd.Timedelta(days=val_days)
    return val_start, test_start


def time_split(df: pd.DataFrame, val_days: int = VAL_DAYS, test_days: int = TEST_DAYS):
    """Chronological split: [train | val | test]."""
    val_start, test_start = split_dates(df, val_days, test_days)
    train = df[df["date"] < val_start].reset_index(drop=True)
    val = df[(df["date"] >= val_start) & (df["date"] < test_start)].reset_index(drop=True)
    test = df[df["date"] >= test_start].reset_index(drop=True)
    return train, val, test


def clean(df: pd.DataFrame, fit_end: pd.Timestamp | None = None, spike_z: float = SPIKE_Z) -> pd.DataFrame:
    """Fill missing prices and blank out data-entry spikes.

    Statistics are computed per (store, item) on dates before ``fit_end`` only, so
    nothing from the validation or test period leaks into cleaning. Spikes are set to
    NaN rather than dropped, so the daily calendar stays intact.
    """
    df = df.copy()
    fit = df if fit_end is None else df[df["date"] < fit_end]

    # Price: each series has a regular price and a promo price, so fill a gap with
    # the median price of the same series on the same promo status.
    price_key = KEYS + ["on_promo"]
    typical_price = fit.groupby(price_key)["price"].median().rename("typical_price")
    df = df.join(typical_price, on=price_key)
    df["price"] = df["price"].fillna(df["typical_price"])
    df = df.drop(columns="typical_price")

    # Spikes: robust z-score against the series' own median and MAD. Promo days are
    # exempt, because every extreme value in this data is real promo demand.
    stats = fit.groupby(KEYS)["sales"].agg(
        med="median", mad=lambda s: (s - s.median()).abs().median()
    )
    df = df.join(stats, on=KEYS)
    robust_z = (df["sales"] - df["med"]) / (1.4826 * df["mad"].clip(lower=1.0))
    spike = (robust_z > spike_z) & (df["on_promo"] == 0)
    df.loc[spike, "sales"] = float("nan")
    return df.drop(columns=["med", "mad"]).reset_index(drop=True)


def complete_calendar(df: pd.DataFrame) -> pd.DataFrame:
    """Give every (store, item) one row per calendar day so shift(k) means k days.

    Days absent from the export get NaN sales; they are never used as targets.
    """
    dates = pd.date_range(df["date"].min(), df["date"].max(), freq="D")
    full = pd.MultiIndex.from_product(
        [sorted(df["store_id"].unique()), sorted(df["item_id"].unique()), dates],
        names=KEYS + ["date"],
    )
    out = df.set_index(KEYS + ["date"]).reindex(full).reset_index()
    return out.sort_values(KEYS + ["date"]).reset_index(drop=True)
