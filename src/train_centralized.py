"""Centralized PyTorch baseline for next-hour station demand forecasting."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from device import get_training_device


ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "processed"
OUTPUT_DIR = ROOT / "outputs"

FEATURES = [
    "energy_kwh",
    "session_count",
    "duration_seconds",
    "session_count_lag_1h",
    "session_count_lag_24h",
    "session_count_lag_168h",
    "active_lag_1h",
    "active_lag_24h",
    "active_lag_168h",
    "lag_1h",
    "lag_24h",
    "lag_168h",
    "rolling_24h_mean",
    "rolling_168h_mean",
    "rolling_24h_max",
    "rolling_168h_max",
    "rolling_24h_active_rate",
    "rolling_168h_active_rate",
    "hours_since_last_active",
    "trend_1h_vs_24h",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "month_sin",
    "month_cos",
    "is_weekend",
    "is_friday",
    "is_monday",
    "is_scotland_bank_holiday",
    "is_christmas_period",
    "is_summer_holiday_period",
    "is_easter_period",
    "days_since_bank_holiday",
    "days_until_bank_holiday",
    "site_is_car_park",
    "site_is_transport",
    "site_is_retail",
    "site_is_hospital",
    "site_is_education",
    "site_is_leisure",
    "site_is_council",
    "site_name_token_count",
    "client_id_is_numeric",
    "client_id_has_uc_prefix",
    "client_id_has_apt_prefix",
    "connector_type_count",
    "connector_id_count",
    "report_sessions_mean",
    "report_power_mean",
    "report_faults_mean",
    "report_uptime_mean",
    "report_faults_per_session",
    "report_public_share",
]
TARGET = "target_energy_kwh"
CLIENT_STAT_FEATURES = [
    "client_train_mean_energy",
    "client_train_std_energy",
    "client_train_zero_share",
]

BASE_FEATURE_NAMES = {
    "energy_kwh",
    "lag_1h",
    "lag_24h",
    "lag_168h",
    "rolling_24h_mean",
    "rolling_168h_mean",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "month_sin",
    "month_cos",
}

ENGINEERED_BASE_FEATURE_NAMES = {
    "session_count",
    "duration_seconds",
    "session_count_lag_1h",
    "session_count_lag_24h",
    "session_count_lag_168h",
    "active_lag_1h",
    "active_lag_24h",
    "active_lag_168h",
    "rolling_24h_max",
    "rolling_168h_max",
    "rolling_24h_active_rate",
    "rolling_168h_active_rate",
    "hours_since_last_active",
    "trend_1h_vs_24h",
}

CALENDAR_FEATURE_NAMES = {
    "is_weekend",
    "is_friday",
    "is_monday",
    "is_scotland_bank_holiday",
    "is_christmas_period",
    "is_summer_holiday_period",
    "is_easter_period",
    "days_since_bank_holiday",
    "days_until_bank_holiday",
}

CONTEXT_FEATURE_PREFIXES = ("site_", "client_id_", "connector_", "report_")


def available_features(data: pd.DataFrame, feature_set: str = "all") -> list[str]:
    features = [feature for feature in FEATURES if feature in data.columns]
    connector_share_features = sorted(column for column in data.columns if column.startswith("connector_share_"))
    features = [*features, *connector_share_features]
    if feature_set == "all":
        return features
    if feature_set == "base":
        keep = BASE_FEATURE_NAMES
    elif feature_set == "calendar":
        keep = BASE_FEATURE_NAMES | ENGINEERED_BASE_FEATURE_NAMES | CALENDAR_FEATURE_NAMES
    elif feature_set == "context":
        keep = BASE_FEATURE_NAMES | ENGINEERED_BASE_FEATURE_NAMES | {
            feature for feature in features if feature.startswith(CONTEXT_FEATURE_PREFIXES)
        }
    else:
        raise ValueError(f"Unsupported feature set: {feature_set}")
    return [feature for feature in features if feature in keep]


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class MLP(nn.Module):
    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def add_client_stats(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    features: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    train_out, test_out, features_out = add_client_stats_many(train_df, [test_df], features)
    return train_out, test_out[0], features_out


def add_client_stats_many(
    train_df: pd.DataFrame,
    other_dfs: list[pd.DataFrame],
    features: list[str],
) -> tuple[pd.DataFrame, list[pd.DataFrame], list[str]]:
    stats = train_df.groupby("client_id")["energy_kwh"].agg(
        client_train_mean_energy="mean",
        client_train_std_energy="std",
        client_train_zero_share=lambda series: float((series == 0).mean()),
    )
    stats = stats.fillna(0.0)
    train_out = train_df.merge(stats, left_on="client_id", right_index=True, how="left")
    other_out = [df.merge(stats, left_on="client_id", right_index=True, how="left") for df in other_dfs]
    for column in CLIENT_STAT_FEATURES:
        train_out[column] = train_out[column].fillna(0.0)
        for df in other_out:
            df[column] = df[column].fillna(0.0)
    return train_out, other_out, [*features, *CLIENT_STAT_FEATURES]


def metrics(pred: np.ndarray, true: np.ndarray) -> dict[str, float]:
    error = pred - true
    mae = np.mean(np.abs(error))
    rmse = np.sqrt(np.mean(error**2))
    mask = true > 1e-6
    mape = np.mean(np.abs(error[mask] / true[mask])) * 100 if mask.any() else float("nan")
    return {"mae": float(mae), "rmse": float(rmse), "mape_nonzero": float(mape)}


def transform_target(y: np.ndarray, transform: str) -> np.ndarray:
    y = np.clip(y, 0, None)
    if transform == "raw":
        return y
    if transform == "log1p":
        return np.log1p(y)
    raise ValueError(f"Unsupported target transform: {transform}")


def inverse_transform_target(y: np.ndarray, transform: str) -> np.ndarray:
    if transform == "raw":
        return y
    if transform == "log1p":
        return np.expm1(y).clip(min=0)
    raise ValueError(f"Unsupported target transform: {transform}")


def build_loss(loss_name: str) -> nn.Module:
    if loss_name == "mse":
        return nn.MSELoss()
    if loss_name == "smoothl1":
        return nn.SmoothL1Loss()
    raise ValueError(f"Unsupported loss: {loss_name}")


def weighted_loss(pred: torch.Tensor, target: torch.Tensor, loss_name: str, positive_weight: float) -> torch.Tensor:
    if loss_name == "mse":
        per_row = (pred - target) ** 2
    elif loss_name == "smoothl1":
        per_row = nn.functional.smooth_l1_loss(pred, target, reduction="none")
    else:
        raise ValueError(f"Unsupported loss: {loss_name}")
    if positive_weight > 1.0:
        weights = torch.where(target > 1e-6, positive_weight, 1.0)
        return (per_row * weights).mean()
    return per_row.mean()


def chronological_split(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Timestamp, pd.Timestamp]:
    train_end = data["time_bucket"].quantile(0.7)
    test_start = data["time_bucket"].quantile(0.8)
    train_df = data[data["time_bucket"] <= train_end].copy()
    val_df = data[(data["time_bucket"] > train_end) & (data["time_bucket"] <= test_start)].copy()
    test_df = data[data["time_bucket"] > test_start].copy()
    return train_df, val_df, test_df, train_end, test_start


def predict(model: nn.Module, x: np.ndarray, device, batch_size: int, target_transform: str) -> np.ndarray:
    model.eval()
    predictions = []
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            xb = torch.from_numpy(x[start : start + batch_size]).to(device)
            predictions.append(model(xb).cpu().numpy())
    return inverse_transform_target(np.concatenate(predictions), target_transform)


def train(
    input_path: Path,
    epochs: int,
    batch_size: int,
    output_path: Path,
    target_transform: str,
    seed: int,
    loss_name: str,
    use_client_stats: bool,
    patience: int,
    model_output: Path | None,
    feature_set: str,
    positive_weight: float,
) -> None:
    set_seed(seed)
    device = get_training_device()
    print(f"Using device: {device}")

    data = pd.read_csv(
        input_path,
        parse_dates=["time_bucket"],
        dtype={"client_id": str, "site_name": str},
        low_memory=False,
    )
    train_df, val_df, test_df, train_end, test_start = chronological_split(data)
    features = available_features(data, feature_set)
    if use_client_stats:
        train_df, (val_df, test_df), features = add_client_stats_many(train_df, [val_df, test_df], features)

    x_train = train_df[features].to_numpy(np.float32)
    y_train_raw = train_df[TARGET].to_numpy(np.float32)
    x_val = val_df[features].to_numpy(np.float32)
    y_val = np.clip(val_df[TARGET].to_numpy(np.float32), 0, None)
    x_test = test_df[features].to_numpy(np.float32)
    y_test = test_df[TARGET].to_numpy(np.float32)
    y_test = np.clip(y_test, 0, None)
    y_train = transform_target(y_train_raw, target_transform).astype(np.float32)

    mean = x_train.mean(axis=0)
    std = x_train.std(axis=0)
    std[std == 0] = 1
    x_train = (x_train - mean) / std
    x_val = (x_val - mean) / std
    x_test = (x_test - mean) / std

    loader = DataLoader(
        TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)),
        batch_size=batch_size,
        shuffle=True,
        pin_memory=device.type == "cuda",
    )

    model = MLP(len(features)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = build_loss(loss_name)
    best_state = copy_state = None
    best_val_mae = float("inf")
    epochs_without_improvement = 0
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            if positive_weight > 1.0:
                loss = weighted_loss(model(xb), yb, loss_name, positive_weight)
            else:
                loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        val_pred = predict(model, x_val, device, batch_size, target_transform)
        val_metrics = metrics(val_pred, y_val)
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), **{f"val_{k}": v for k, v in val_metrics.items()}})
        print(f"epoch={epoch} train_{loss_name}={np.mean(losses):.4f} val_mae={val_metrics['mae']:.4f}")
        if val_metrics["mae"] < best_val_mae:
            best_val_mae = val_metrics["mae"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if patience > 0 and epochs_without_improvement >= patience:
                print(f"early_stop epoch={epoch} best_val_mae={best_val_mae:.4f}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    if model_output is not None:
        model_output.parent.mkdir(exist_ok=True)
        torch.save(
            {
                "state_dict": model.state_dict(),
                "features": features,
                "feature_mean": mean,
                "feature_std": std,
                "target_transform": target_transform,
                "loss": loss_name,
                "client_stats": use_client_stats,
                "best_epoch": min(history, key=lambda row: row["val_mae"])["epoch"] if history else None,
            },
            model_output,
        )
    pred = predict(model, x_test, device, batch_size, target_transform)
    result = metrics(pred, y_test)
    result.update(
        {
            "model": "centralized_mlp",
            "device": str(device),
            "train_rows": int(len(train_df)),
            "val_rows": int(len(val_df)),
            "test_rows": int(len(test_df)),
            "train_end": str(train_end),
            "test_start": str(test_start),
            "epochs": epochs,
            "best_epoch": min(history, key=lambda row: row["val_mae"])["epoch"] if history else None,
            "best_val_mae": best_val_mae,
            "target_transform": target_transform,
            "seed": seed,
            "loss": loss_name,
            "client_stats": use_client_stats,
            "feature_count": len(features),
            "feature_set": feature_set,
            "positive_weight": positive_weight,
            "history": history,
            "model_output": str(model_output) if model_output else "",
        }
    )

    output_path.parent.mkdir(exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=PROCESSED_DIR / "supervised_top50_hourly.csv")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR / "centralized_metrics.json")
    parser.add_argument("--target-transform", choices=["raw", "log1p"], default="raw")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--loss", choices=["mse", "smoothl1"], default="mse")
    parser.add_argument("--client-stats", action="store_true")
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--model-output", type=Path, default=None)
    parser.add_argument("--feature-set", choices=["base", "calendar", "context", "all"], default="all")
    parser.add_argument("--positive-weight", type=float, default=1.0)
    args = parser.parse_args()
    train(
        args.input,
        args.epochs,
        args.batch_size,
        args.output,
        args.target_transform,
        args.seed,
        args.loss,
        args.client_stats,
        args.patience,
        args.model_output,
        args.feature_set,
        args.positive_weight,
    )


if __name__ == "__main__":
    main()
