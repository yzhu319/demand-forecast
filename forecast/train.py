import copy

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader

from forecast import config as C
from forecast.data import clean, complete_calendar, load_sales, split_dates, time_split
from forecast.dataset import SalesDataset, make_index
from forecast.evaluate import compute_metrics, format_report
from forecast.features import NUM_COLS, apply_level_encodings, build_features, fit_level_encodings
from forecast.model import DemandMLP, to_units


def train_one_epoch(model, loader, optimizer, loss_fn):
    model.train()
    total = 0.0
    for store, item, x, y in loader:
        optimizer.zero_grad()
        loss = loss_fn(model(store, item, x), y)
        loss.backward()
        optimizer.step()
        total += loss.item()
    return total / len(loader)


@torch.no_grad()
def predict(model, loader, loss_fn):
    """Mean loss and log1p-scale predictions, in eval mode."""
    model.eval()
    total, preds = 0.0, []
    for store, item, x, y in loader:
        pred = model(store, item, x)
        total += loss_fn(pred, y).item() * len(y)
        preds.append(pred)
    return total / len(loader.dataset), torch.cat(preds)


def prepare_data():
    """Load -> clean -> daily calendar -> causal features -> split -> train-fit encodings and scaling."""
    raw = load_sales()
    val_start, _ = split_dates(raw)
    df = complete_calendar(clean(raw, fit_end=val_start))
    df = build_features(df)
    df["baseline_pred"] = df[f"lag_{C.HORIZON}"]  # seasonal naive: same weekday last week

    train_df, val_df, test_df = time_split(df)
    enc = fit_level_encodings(train_df)
    train_df, val_df, test_df = (apply_level_encodings(d, enc) for d in (train_df, val_df, test_df))

    scaler = StandardScaler().fit(train_df[NUM_COLS])
    for d in (train_df, val_df, test_df):
        d[NUM_COLS] = scaler.transform(d[NUM_COLS])
    return train_df, val_df, test_df, scaler, enc


def main():
    torch.manual_seed(C.SEED)
    np.random.seed(C.SEED)

    train_df, val_df, test_df, scaler, enc = prepare_data()
    for name, d in (("train", train_df), ("val", val_df), ("test", test_df)):
        print(f"{name:<5} rows={len(d):>6}  {d['date'].min().date()} -> {d['date'].max().date()}")

    store_index = make_index(train_df["store_id"])
    item_index = make_index(train_df["item_id"])
    datasets = {n: SalesDataset(d, store_index, item_index) for n, d in (("train", train_df), ("val", val_df), ("test", test_df))}
    train_loader = DataLoader(datasets["train"], batch_size=C.BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(datasets["val"], batch_size=C.BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(datasets["test"], batch_size=C.BATCH_SIZE, shuffle=False)

    model = DemandMLP(
        n_stores=len(store_index),
        n_items=len(item_index),
        n_num=len(NUM_COLS),
        emb_dim=C.EMB_DIM,
        hidden=C.HIDDEN,
        dropout=C.DROPOUT,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=C.LR, weight_decay=C.WEIGHT_DECAY)
    loss_fn = nn.MSELoss()

    best_loss, best_state, best_epoch, bad_epochs = float("inf"), None, -1, 0
    for epoch in range(C.EPOCHS):
        train_loss = train_one_epoch(model, train_loader, optimizer, loss_fn)
        val_loss, _ = predict(model, val_loader, loss_fn)
        print(f"epoch {epoch:02d}  train {train_loss:.4f}  val {val_loss:.4f}")

        if val_loss < best_loss:
            best_loss, best_state, best_epoch, bad_epochs = val_loss, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            bad_epochs += 1
            if bad_epochs >= C.PATIENCE:
                print("early stopping")
                break

    model.load_state_dict(best_state)
    print(f"best epoch {best_epoch:02d}  val {best_loss:.4f}")

    for name, d, loader in (("val", val_df, val_loader), ("test", test_df, test_loader)):
        _, log_pred = predict(model, loader, loss_fn)
        y = d["sales"].values
        results = {
            "seasonal_naive": compute_metrics(y, d["baseline_pred"].values),
            "mlp": compute_metrics(y, to_units(log_pred).numpy()),
        }
        print(f"\n[{name}] units sold, {len(d)} rows")
        print(format_report(results))
        improvement = 1 - results["mlp"]["WAPE"] / results["seasonal_naive"]["WAPE"]
        print(f"MLP improves WAPE over baseline by {improvement:.1%}")

    torch.save(
        {
            "state_dict": model.state_dict(),
            "num_cols": NUM_COLS,
            "scaler_mean": scaler.mean_,
            "scaler_scale": scaler.scale_,
            "store_index": store_index,
            "item_index": item_index,
            "level_encodings": {k: v.to_dict() for k, v in enc.items()},
        },
        C.CHECKPOINT_PATH,
    )


if __name__ == "__main__":
    main()
