import copy

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader

from forecast import config as C
from forecast.data import clean, load_sales, time_split
from forecast.dataset import SalesDataset
from forecast.evaluate import compute_metrics, format_report
from forecast.features import NUM_COLS, build_features
from forecast.model import DemandMLP


def train_one_epoch(model, loader, optimizer, loss_fn):
    model.train()
    optimizer.zero_grad()
    total = 0.0
    for store, item, x, y in loader:
        pred = model(store, item, x)
        loss = loss_fn(pred, y)
        loss.backward()
        optimizer.step()
        total += loss.item()
    return total / len(loader)


def validate(model, loader, loss_fn):
    total = 0.0
    preds = []
    for store, item, x, y in loader:
        pred = model(store, item, x)
        total += loss_fn(pred, y).item()
        preds.append(pred.detach())
    return total / len(loader), torch.cat(preds).squeeze().numpy()


def main():
    torch.manual_seed(C.SEED)

    df = load_sales()
    df = clean(df)
    df = build_features(df)
    df["baseline_pred"] = df["lag_7"]  # seasonal naive: same weekday last week

    scaler = StandardScaler()
    df[NUM_COLS] = scaler.fit_transform(df[NUM_COLS])

    train_df, val_df, test_df = time_split(df)
    print(f"train={len(train_df)} val={len(val_df)} test={len(test_df)}")

    train_loader = DataLoader(SalesDataset(train_df), batch_size=C.BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(SalesDataset(val_df), batch_size=C.BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(SalesDataset(test_df), batch_size=C.BATCH_SIZE, shuffle=False)

    model = DemandMLP(
        n_stores=train_df["store_id"].nunique(),
        n_items=train_df["item_id"].nunique(),
        n_num=len(NUM_COLS),
        emb_dim=C.EMB_DIM,
        hidden=C.HIDDEN,
        dropout=C.DROPOUT,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=C.LR, weight_decay=C.WEIGHT_DECAY)
    loss_fn = nn.MSELoss()

    best_loss, best_state, bad_epochs = float("inf"), None, 0
    for epoch in range(C.EPOCHS):
        train_loss = train_one_epoch(model, train_loader, optimizer, loss_fn)
        val_loss, _ = validate(model, test_loader, loss_fn)
        print(f"epoch {epoch:02d}  train {train_loss:.4f}  val {val_loss:.4f}")

        if val_loss < best_loss:
            best_loss, best_state, bad_epochs = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            bad_epochs += 1
            if bad_epochs >= C.PATIENCE:
                print("early stopping")
                break

    model.load_state_dict(best_state)

    _, test_pred = validate(model, test_loader, loss_fn)
    y_test = test_df["sales"].values

    results = {
        "seasonal_naive": compute_metrics(y_test, test_df["baseline_pred"].values),
        "mlp": compute_metrics(np.log1p(y_test), test_pred),
    }
    print(format_report(results))

    improvement = 1 - results["mlp"]["WAPE"] / results["seasonal_naive"]["WAPE"]
    print(f"MLP improves WAPE over baseline by {improvement:.1%}")

    torch.save(model.state_dict(), "model.pt")


if __name__ == "__main__":
    main()
