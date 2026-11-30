DATA_PATH = "data/sales.csv"

# Orders placed today arrive in 7 days, so we forecast 7 days ahead:
# a row's target is sales on day t, and every sales-derived feature may only
# use sales from day t - HORIZON or earlier.
HORIZON = 7

VAL_DAYS = 56
TEST_DAYS = 56

LAGS = [7, 14, 21, 28]  # every lag must be >= HORIZON
ROLL_WINDOWS = [7, 28]  # rolling means end at day t - HORIZON

# Spike filter: a non-promo day is treated as a data-entry error when it sits
# more than SPIKE_Z robust standard deviations above its own series' median.
SPIKE_Z = 10.0

BATCH_SIZE = 256
EPOCHS = 30
LR = 1e-3
WEIGHT_DECAY = 1e-5
PATIENCE = 4

EMB_DIM = 8
HIDDEN = 64
DROPOUT = 0.2

SEED = 42
CHECKPOINT_PATH = "model.pt"
