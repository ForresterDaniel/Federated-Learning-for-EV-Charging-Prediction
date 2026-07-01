"""GPU-based Temporal Convolutional Network forecasting pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from device import get_training_device
from train_centralized import inverse_transform_target, metrics, set_seed, transform_target


ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "processed"
OUTPUT_DIR = ROOT / "outputs"

SEQUENCE_FEATURES = [
    "energy_kwh",
    "lag_1h",
    "lag_24h",
    "lag_168h",
    "rolling_24h_mean",
    "rolling_168h_mean",
    "rolling_24h_max",
    "rolling_168h_max",
    "trend_1h_vs_24h",
    "session_count",
    "duration_seconds",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "month_sin",
    "month_cos",
]
TARGET = "target_energy_kwh"


class SequenceDataset(Dataset):
    def __init__(
        self,
        frame: pd.DataFrame,
        features: list[str],
        window: int,
        feature_mean: np.ndarray,
        feature_std: np.ndarray,
        target_transform: str,
        stride: int = 1,
        max_sequences: int | None = None,
        seed: int = 42,
    ) -> None:
        self.features = features
        self.window = window
        self.target_transform = target_transform
        self.series: list[tuple[np.ndarray, np.ndarray]] = []
        self.index: list[tuple[int, int]] = []

        for _, group in frame.groupby("client_id", sort=False):
            group = group.sort_values("time_bucket")
            x = group[features].to_numpy(np.float32)
            x = ((x - feature_mean) / feature_std).astype(np.float32)
            y = transform_target(group[TARGET].to_numpy(np.float32), target_transform).astype(np.float32)
            if len(group) < window:
                continue
            series_idx = len(self.series)
            self.series.append((x, y))
            self.index.extend((series_idx, pos) for pos in range(window - 1, len(group), stride))

        if max_sequences is not None and len(self.index) > max_sequences:
            rng = np.random.default_rng(seed)
            selected = rng.choice(len(self.index), size=max_sequences, replace=False)
            self.index = [self.index[int(i)] for i in selected]

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int):
        series_idx, pos = self.index[idx]
        x, y = self.series[series_idx]
        start = pos - self.window + 1
        return torch.from_numpy(x[start : pos + 1].T), torch.tensor(y[pos], dtype=torch.float32)


class ResidualBlock(nn.Module):
    def __init__(self, channels: int, dilation: int, dropout: float) -> None:
        super().__init__()
        padding = dilation
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=3, padding=padding, dilation=dilation),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size=3, padding=padding, dilation=dilation),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(x)
        if out.size(-1) > x.size(-1):
            out = out[..., : x.size(-1)]
        return x + out


class TCNRegressor(nn.Module):
    def __init__(self, input_dim: int, channels: int, levels: int, dropout: float) -> None:
        super().__init__()
        self.input = nn.Conv1d(input_dim, channels, kernel_size=1)
        self.blocks = nn.Sequential(
            *[ResidualBlock(channels, dilation=2**level, dropout=dropout) for level in range(levels)]
        )
        self.head = nn.Sequential(
            nn.Linear(channels, channels // 2),
            nn.ReLU(),
            nn.Linear(channels // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input(x)
        x = self.blocks(x)
        x = x[..., -1]
        return self.head(x).squeeze(-1)


def chronological_split(data: pd.DataFrame):
    train_end = data["time_bucket"].quantile(0.7)
    test_start = data["time_bucket"].quantile(0.8)
    train_df = data[data["time_bucket"] <= train_end].copy()
    val_df = data[(data["time_bucket"] > train_end) & (data["time_bucket"] <= test_start)].copy()
    test_df = data[data["time_bucket"] > test_start].copy()
    return train_df, val_df, test_df, train_end, test_start


def evaluate(model, loader, device, target_transform: str) -> dict[str, float]:
    model.eval()
    preds = []
    trues = []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            pred = model(xb).cpu().numpy()
            preds.append(pred)
            trues.append(yb.numpy())
    pred_raw = inverse_transform_target(np.concatenate(preds), target_transform)
    true_raw = inverse_transform_target(np.concatenate(trues), target_transform)
    return metrics(pred_raw, true_raw)


def train(args) -> None:
    set_seed(args.seed)
    device = get_training_device()
    print(f"Using device: {device}")

    data = pd.read_csv(
        args.input,
        parse_dates=["time_bucket"],
        dtype={"client_id": str, "site_name": str},
        low_memory=False,
    )
    data[TARGET] = data[TARGET].clip(lower=0.0)
    features = [feature for feature in SEQUENCE_FEATURES if feature in data.columns]
    train_df, val_df, test_df, train_end, test_start = chronological_split(data)

    feature_mean = train_df[features].to_numpy(np.float32).mean(axis=0)
    feature_std = train_df[features].to_numpy(np.float32).std(axis=0)
    feature_std[feature_std == 0] = 1

    train_ds = SequenceDataset(
        train_df,
        features,
        args.window,
        feature_mean,
        feature_std,
        args.target_transform,
        stride=args.train_stride,
        max_sequences=args.max_train_sequences,
        seed=args.seed,
    )
    val_ds = SequenceDataset(
        val_df,
        features,
        args.window,
        feature_mean,
        feature_std,
        args.target_transform,
        stride=args.eval_stride,
    )
    test_ds = SequenceDataset(
        test_df,
        features,
        args.window,
        feature_mean,
        feature_std,
        args.target_transform,
        stride=args.eval_stride,
    )
    print(f"sequence rows train={len(train_ds):,} val={len(val_ds):,} test={len(test_ds):,}")

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = TCNRegressor(len(features), args.channels, args.levels, args.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.SmoothL1Loss() if args.loss == "smoothl1" else nn.MSELoss()

    best_state = None
    best_val_mae = float("inf")
    epochs_without_improvement = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(loss.item())

        val_metrics = evaluate(model, val_loader, device, args.target_transform)
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), **{f"val_{k}": v for k, v in val_metrics.items()}})
        print(f"epoch={epoch} train_{args.loss}={np.mean(losses):.4f} val_mae={val_metrics['mae']:.4f}")

        if val_metrics["mae"] < best_val_mae:
            best_val_mae = val_metrics["mae"]
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if args.patience > 0 and epochs_without_improvement >= args.patience:
                print(f"early_stop epoch={epoch} best_val_mae={best_val_mae:.4f}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    test_metrics = evaluate(model, test_loader, device, args.target_transform)
    best_epoch = min(history, key=lambda row: row["val_mae"])["epoch"] if history else None

    result = {
        **test_metrics,
        "model": "tcn_regressor",
        "device": str(device),
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "test_rows": int(len(test_df)),
        "train_sequences": int(len(train_ds)),
        "val_sequences": int(len(val_ds)),
        "test_sequences": int(len(test_ds)),
        "train_end": str(train_end),
        "test_start": str(test_start),
        "features": features,
        "feature_count": len(features),
        "window": args.window,
        "train_stride": args.train_stride,
        "eval_stride": args.eval_stride,
        "max_train_sequences": args.max_train_sequences,
        "channels": args.channels,
        "levels": args.levels,
        "dropout": args.dropout,
        "loss": args.loss,
        "target_transform": args.target_transform,
        "epochs": args.epochs,
        "best_epoch": best_epoch,
        "best_val_mae": best_val_mae,
        "seed": args.seed,
        "history": history,
    }

    args.output.parent.mkdir(exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    if args.model_output:
        args.model_output.parent.mkdir(exist_ok=True)
        torch.save(
            {
                "state_dict": model.state_dict(),
                "features": features,
                "feature_mean": feature_mean,
                "feature_std": feature_std,
                "config": result,
            },
            args.model_output,
        )

    if args.figure_output:
        args.figure_output.parent.mkdir(exist_ok=True)
        epochs = [row["epoch"] for row in history]
        plt.figure(figsize=(8, 5))
        plt.plot(epochs, [row["val_mae"] for row in history], marker="o", label="Validation MAE")
        plt.plot(epochs, [row["val_rmse"] for row in history], marker="o", label="Validation RMSE")
        plt.xlabel("Epoch")
        plt.ylabel("kWh")
        plt.title("TCN Validation History")
        plt.legend()
        plt.tight_layout()
        plt.savefig(args.figure_output, dpi=180)
        plt.close()

    print(json.dumps(result, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=PROCESSED_DIR / "supervised_top100_hourly.csv")
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR / "tcn_metrics.json")
    parser.add_argument("--model-output", type=Path, default=None)
    parser.add_argument("--figure-output", type=Path, default=None)
    parser.add_argument("--window", type=int, default=168)
    parser.add_argument("--train-stride", type=int, default=1)
    parser.add_argument("--eval-stride", type=int, default=1)
    parser.add_argument("--max-train-sequences", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--channels", type=int, default=64)
    parser.add_argument("--levels", type=int, default=5)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--loss", choices=["mse", "smoothl1"], default="smoothl1")
    parser.add_argument("--target-transform", choices=["raw", "log1p"], default="log1p")
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
