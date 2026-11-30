DATA_PATH = "data/sales.csv"

# Orders placed today arrive in 7 days, so we forecast 7 days ahead.
HORIZON = 7

VAL_DAYS = 56
TEST_DAYS = 56

LAGS = [1, 7, 14, 28]
ROLL_WINDOWS = [7, 28]

BATCH_SIZE = 256
EPOCHS = 30
LR = 1e-3
WEIGHT_DECAY = 1e-5
PATIENCE = 4

EMB_DIM = 8
HIDDEN = 64
DROPOUT = 0.2

SEED = 42
