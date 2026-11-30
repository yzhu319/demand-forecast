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

1. Clean the raw export: fill missing prices with the series' regular or promo price, and blank
   non-promo data-entry spikes (robust z-score within each store-item series). Cleaning statistics
   come from training dates only.
2. Reindex every store-item series to a full daily calendar, so a lag of k rows is a lag of k days.
3. Build **causal** features for a 7-day horizon (`HORIZON`): every sales-derived feature uses only
   sales from day `t − 7` or earlier — lags 7/14/21/28, rolling means ending at `t − 7` — plus the
   target day's calendar (one-hot weekday, cyclic month), promo flag and price.
4. Time-based split: last 8 weeks = test, previous 8 weeks = validation (exactly 56 days each).
   Level encodings (per-item and per-store-item mean) and the feature scaler are fit on train only.
5. Model: small MLP with store and item embeddings, trained with MSE on `log1p(sales)`.
6. Early stopping on validation loss; the test set is scored once, in units sold, against the baseline.

Training saves `model.pt` with the weights plus everything needed to score new data: feature list,
scaler statistics, id → embedding-row maps and level encodings.

## Usage

```bash
pip install -r requirements.txt
python -m forecast.train
pytest -q        # pyproject.toml puts the repo root on the import path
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
