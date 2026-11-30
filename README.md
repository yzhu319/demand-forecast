# demand-forecast

Daily unit-demand forecasting for store × item replenishment.

## Problem

Each night the replenishment system places orders that arrive **7 days later** (supplier lead time).
To size those orders we need, for every `(store_id, item_id)`, a forecast of unit sales **7 days ahead**
of the forecast date.

Business metric: **WAPE** (weighted absolute percentage error) on held-out weeks, compared against a
seasonal-naive baseline ("same weekday last week"). The model ships only if it beats the baseline.

## Data

`data/sales.csv` — one row per store-day-item.

| column     | description                                  |
|------------|----------------------------------------------|
| date       | calendar date                                |
| store_id   | store identifier (1–4)                       |
| item_id    | item identifier (1–10)                       |
| sales      | units sold that day                          |
| on_promo   | 1 if the item was on promotion (known ahead) |
| price      | shelf price that day                         |

## Approach

1. Clean the raw export (drop anomalous spikes, fill missing prices).
2. Build features: calendar, sales lags, rolling means, per-item / per-store-item level encodings.
3. Time-based split: last 8 weeks = test, previous 8 weeks = validation.
4. Model: small MLP with store and item embeddings, trained on `log1p(sales)`.
5. Early stopping on validation loss, then report test metrics vs. baseline.

## Usage

```bash
pip install -r requirements.txt
python -m forecast.train
pytest -q
```

## Layout

```
forecast/
  config.py     # hyperparameters and paths
  data.py       # loading, cleaning, splitting
  features.py   # feature engineering
  dataset.py    # torch Dataset
  model.py      # DemandMLP
  train.py      # training loop + evaluation entry point
  evaluate.py   # metrics
tests/
  test_features.py
```
