import argparse

import matplotlib
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

matplotlib.use("Agg")
import matplotlib.pyplot as plt

LOOK_BACK = 24  # past 24 hours as input window
HORIZON = 4  # predict 4 hours ahead
HIDDEN_SIZE = 64
NUM_LAYERS = 2
DROPOUT = 0.2
LR = 1e-3
EPOCHS = 150
BATCH_SIZE = 32
VAL_SPLIT = 0.2  # last 20 % of July for validation


# ── 4. Build sequences ───────────────────────────────────────────────────────
def make_sequences(series, look_back, horizon):
    X, Y = [], []
    for i in range(len(series) - look_back - horizon + 1):
        X.append(series[i : i + look_back])
        Y.append(series[i + look_back : i + look_back + horizon])
    return np.array(X, dtype=np.float32), np.array(Y, dtype=np.float32)


class LSTM4Ahead(nn.Module):
    def __init__(
        self, input_size=1, hidden_size=64, num_layers=2, dropout=0.2, horizon=4
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size,
            hidden_size,
            num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc = nn.Linear(hidden_size, horizon)

    def forward(self, x):
        out, _ = self.lstm(x)  # (B, T, H)
        return self.fc(out[:, -1, :])  # (B, horizon)


def split_data(jul, aug):
    cut = int(len(jul) * (1 - VAL_SPLIT))
    train, val = jul[:cut], jul[cut:]
    if any(
        v.ndim != 1 or len(v) < LOOK_BACK + HORIZON or not np.isfinite(v).all()
        for v in (train, val, aug)
    ):
        raise ValueError(
            "Provide finite 1D arrays with at least 28 hours in each split"
        )
    mu, sig = train.mean(), train.std()
    if sig == 0:
        raise ValueError("Training series is constant")
    return (
        mu,
        sig,
        [make_sequences((v - mu) / sig, LOOK_BACK, HORIZON) for v in (train, val, aug)],
    )


def main():
    parser = argparse.ArgumentParser(description="Four-hour NO2 forecast")
    parser.add_argument(
        "arrays", nargs="*", help="July and August .npy files in that order"
    )
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--output", default="forecast.png")
    args = parser.parse_args()
    if (
        args.epochs < 1
        or (args.demo and args.arrays)
        or (not args.demo and len(args.arrays) != 2)
    ):
        parser.error("Use --demo or two arrays and a positive epoch count")
    torch.manual_seed(42)
    torch.set_num_threads(2)
    if args.demo:
        print("Synthetic demonstration only")
        x = np.arange(1488)
        jul, aug = np.split(
            (
                5
                + 2 * np.sin(x * np.pi / 12)
                + np.random.default_rng(42).normal(size=len(x))
            ).astype("float32"),
            2,
        )
    else:
        jul, aug = [
            np.load(f, allow_pickle=False).astype("float32") for f in args.arrays
        ]
    mu, sig, ((X_tr, Y_tr), (X_vl, Y_vl), (X_ts, Y_ts)) = split_data(jul, aug)

    def denormalise(x):
        return x * sig + mu

    # tensors  (seq_len=LOOK_BACK, features=1)
    def to_t(arr):
        return torch.tensor(arr).unsqueeze(-1)

    tr_ds = TensorDataset(to_t(X_tr), torch.tensor(Y_tr))
    vl_ds = TensorDataset(to_t(X_vl), torch.tensor(Y_vl))
    ts_ds = TensorDataset(to_t(X_ts), torch.tensor(Y_ts))

    tr_dl = DataLoader(tr_ds, batch_size=BATCH_SIZE, shuffle=True)
    vl_dl = DataLoader(vl_ds, batch_size=BATCH_SIZE)
    ts_dl = DataLoader(ts_ds, batch_size=BATCH_SIZE)

    # ── 5. Model ─────────────────────────────────────────────────────────────────
    model = LSTM4Ahead(
        hidden_size=HIDDEN_SIZE, num_layers=NUM_LAYERS, dropout=DROPOUT, horizon=HORIZON
    )

    criterion = nn.MSELoss()
    optimiser = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimiser, patience=10, factor=0.5
    )

    # ── 6. Training loop ─────────────────────────────────────────────────────────
    train_losses, val_losses = [], []
    best_val = float("inf")
    best_state = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        ep_loss = 0.0
        for xb, yb in tr_dl:
            optimiser.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
            ep_loss += loss.item() * len(xb)
        ep_loss /= len(tr_ds)

        model.eval()
        vl_loss = 0.0
        with torch.no_grad():
            for xb, yb in vl_dl:
                vl_loss += criterion(model(xb), yb).item() * len(xb)
        vl_loss /= len(vl_ds)

        scheduler.step(vl_loss)
        train_losses.append(ep_loss)
        val_losses.append(vl_loss)

        if vl_loss < best_val:
            best_val = vl_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

        if epoch % 25 == 0:
            print(f"Epoch {epoch:3d}  train={ep_loss:.5f}  val={vl_loss:.5f}")

    model.load_state_dict(best_state)
    print(f"\nBest validation MSE (normalised): {best_val:.5f}")

    # ── 7. Per-hour loss on test set ─────────────────────────────────────────────
    model.eval()
    preds_norm, trues_norm = [], []
    with torch.no_grad():
        for xb, yb in ts_dl:
            preds_norm.append(model(xb).numpy())
            trues_norm.append(yb.numpy())

    preds_norm = np.concatenate(preds_norm, axis=0)  # (N, 4)
    trues_norm = np.concatenate(trues_norm, axis=0)

    preds = denormalise(preds_norm)
    trues = denormalise(trues_norm)

    per_hour_mse = np.mean((preds - trues) ** 2, axis=0)
    per_hour_rmse = np.sqrt(per_hour_mse)
    per_hour_mae = np.mean(np.abs(preds - trues), axis=0)

    print("\nPer-hour losses on the test dataset (held out):")
    print(f"{'Horizon (h)':>12} {'MSE':>10} {'RMSE':>10} {'MAE':>10}")
    for h in range(HORIZON):
        print(
            f"{h + 1:>12d} {per_hour_mse[h]:>10.4f} {per_hour_rmse[h]:>10.4f} {per_hour_mae[h]:>10.4f}"
        )

    # ── 8. Plots ─────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(3, 1, figsize=(12, 14))

    # -- 8a  training curves
    ax = axes[0]
    ax.plot(train_losses, label="Train MSE")
    ax.plot(val_losses, label="Validation MSE")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE (normalised)")
    ax.set_title("Training and Validation Loss Curves")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.5)

    # -- 8b  per-hour test loss
    ax = axes[1]
    hours = np.arange(1, HORIZON + 1)
    ax.bar(hours - 0.2, per_hour_mae, width=0.35, label="MAE")
    ax.bar(hours + 0.15, per_hour_rmse, width=0.35, label="RMSE")
    ax.set_xticks(hours)
    ax.set_xticklabels([f"+{h}h" for h in hours])
    ax.set_xlabel("Forecast horizon")
    ax.set_ylabel("Loss value")
    ax.set_title("Per-hour Test Loss by Forecast Horizon")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.5, axis="y")

    # -- 8c  actual vs predicted (first 200 test samples, h=+1)
    ax = axes[2]
    N_SHOW = 200
    ax.plot(trues[:N_SHOW, 0], label="Actual NO2 (+1h)", linewidth=1.0)
    ax.plot(
        preds[:N_SHOW, 0], label="Predicted NO2 (+1h)", linewidth=1.0, linestyle="--"
    )
    ax.set_xlabel("Sample index (test set)")
    ax.set_ylabel("NO2 concentration")
    ax.set_title(
        "Actual vs Predicted NO2 Concentration (1-hour-ahead, up to 200 samples)"
    )
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.5)

    if args.demo:
        fig.suptitle("Synthetic demonstration")
    plt.tight_layout()
    plt.savefig(args.output, dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
