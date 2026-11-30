import pandas as pd

from forecast.config import DATA_PATH, TEST_DAYS, VAL_DAYS


def load_sales(path: str = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"])
    df = df.sort_values(["store_id", "item_id", "date"]).reset_index(drop=True)
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Remove anomalous spikes and fill gaps in the raw export."""
    df = df.copy()

    # Drop data-entry spikes: anything more than 3 std devs from the mean.
    z = (df["sales"] - df["sales"].mean()) / df["sales"].std()
    df = df[z.abs() < 3]

    df["price"] = df["price"].fillna(df["price"].mean())
    return df.reset_index(drop=True)


def time_split(df: pd.DataFrame, val_days: int = VAL_DAYS, test_days: int = TEST_DAYS):
    """Chronological split: [train | val | test]."""
    max_date = df["date"].max()
    test_start = max_date - pd.Timedelta(days=test_days)
    val_start = test_start - pd.Timedelta(days=val_days)

    train = df[df["date"] < val_start].reset_index(drop=True)
    val = df[(df["date"] >= val_start) & (df["date"] < test_start)].reset_index(drop=True)
    test = df[df["date"] >= test_start].reset_index(drop=True)
    return train, val, test
