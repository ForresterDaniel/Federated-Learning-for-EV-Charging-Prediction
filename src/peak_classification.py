"""Centralized and FedAvg peak-risk classification.

Peak target: next-hour demand is above a client-specific training percentile.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from device import get_training_device
from train_centralized import FEATURES, MLP, add_client_stats, set_seed
from train_federated import average_models, model_size_bytes


ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "processed"
OUTPUT_DIR = ROOT / "outputs"
TARGET = "peak_target"
PEAK_EXTRA_FEATURES = [
    "rolling_24h_max",
    "rolling_168h_max",
    "trend_1h_vs_24h",
    "demand_to_client_mean",
    "lag1_to_client_mean",
    "rolling24max_to_client_mean",
]


class FocalLossWithLogits(nn.Module):
    def __init__(self, pos_weight: torch.Tensor, gamma: float = 2.0) -> None:
        super().__init__()
        self.pos_weight = pos_weight
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        bce = nn.functional.binary_cross_entropy_with_logits(
            logits,
            target,
            pos_weight=self.pos_weight,
            reduction="none",
        )
        pt = torch.exp(-bce)
        return (((1 - pt) ** self.gamma) * bce).mean()


def make_peak_target(data: pd.DataFrame, percentile: float) -> tuple[pd.DataFrame, pd.Timestamp, pd.Timestamp]:
    train_end = data["time_bucket"].quantile(0.7)
    test_start = data["time_bucket"].quantile(0.8)
    train_mask = data["time_bucket"] <= train_end
    thresholds = (
        data.loc[train_mask]
        .groupby("client_id")["target_energy_kwh"]
        .quantile(percentile / 100.0)
        .rename("peak_threshold_kwh")
    )
    data = data.merge(thresholds, left_on="client_id", right_index=True, how="left")
    data["peak_threshold_kwh"] = data["peak_threshold_kwh"].fillna(data["target_energy_kwh"].quantile(percentile / 100.0))
    data[TARGET] = (data["target_energy_kwh"] > data["peak_threshold_kwh"]).astype(np.float32)
    return data, train_end, test_start


def add_peak_features(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    train_df, val_df, features = add_client_stats(train_df, val_df, FEATURES)
    stats = train_df.groupby("client_id")["energy_kwh"].agg(
        client_train_mean_energy="mean",
        client_train_std_energy="std",
        client_train_zero_share=lambda series: float((series == 0).mean()),
    ).fillna(0.0)
    test_df = test_df.merge(stats, left_on="client_id", right_index=True, how="left")
    for column in ["client_train_mean_energy", "client_train_std_energy", "client_train_zero_share"]:
        test_df[column] = test_df[column].fillna(0.0)

    frames = []
    for frame in (train_df, val_df, test_df):
        frame = frame.copy()
        denom = frame["client_train_mean_energy"].clip(lower=1e-3)
        frame["demand_to_client_mean"] = frame["energy_kwh"] / denom
        frame["lag1_to_client_mean"] = frame["lag_1h"] / denom
        if "rolling_24h_max" in frame.columns:
            frame["rolling24max_to_client_mean"] = frame["rolling_24h_max"] / denom
        else:
            frame["rolling24max_to_client_mean"] = frame["lag_24h"] / denom
        frames.append(frame)

    available_extra = [column for column in PEAK_EXTRA_FEATURES if column in frames[0].columns]
    return frames[0], frames[1], frames[2], [*features, *available_extra]


def prepare_data(input_path: Path, percentile: float, use_client_stats: bool):
    data = pd.read_csv(
        input_path,
        parse_dates=["time_bucket"],
        dtype={"client_id": str, "site_name": str},
        low_memory=False,
    )
    data["target_energy_kwh"] = data["target_energy_kwh"].clip(lower=0.0)
    data, train_end, test_start = make_peak_target(data, percentile)
    train_df = data[data["time_bucket"] <= train_end].copy()
    val_df = data[(data["time_bucket"] > train_end) & (data["time_bucket"] <= test_start)].copy()
    test_df = data[data["time_bucket"] > test_start].copy()

    features = FEATURES
    if use_client_stats:
        train_df, val_df, test_df, features = add_peak_features(train_df, val_df, test_df)

    x_train = train_df[features].to_numpy(np.float32)
    x_val = val_df[features].to_numpy(np.float32)
    x_test = test_df[features].to_numpy(np.float32)
    y_train = train_df[TARGET].to_numpy(np.float32)
    y_val = val_df[TARGET].to_numpy(np.float32)
    y_test = test_df[TARGET].to_numpy(np.float32)

    mean = x_train.mean(axis=0)
    std = x_train.std(axis=0)
    std[std == 0] = 1
    x_train = ((x_train - mean) / std).astype(np.float32)
    x_val = ((x_val - mean) / std).astype(np.float32)
    x_test = ((x_test - mean) / std).astype(np.float32)

    return train_df, val_df, test_df, x_train, y_train, x_val, y_val, x_test, y_test, features, train_end, test_start


def metrics_at_threshold(prob: np.ndarray, true: np.ndarray, threshold: float) -> dict[str, float]:
    pred = (prob >= threshold).astype(np.float32)
    return {
        "accuracy": float(accuracy_score(true, pred)),
        "precision": float(precision_score(true, pred, zero_division=0)),
        "recall": float(recall_score(true, pred, zero_division=0)),
        "f1": float(f1_score(true, pred, zero_division=0)),
        "positive_rate_pred": float(np.mean(pred)),
    }


def best_f1_threshold(prob: np.ndarray, true: np.ndarray) -> tuple[float, dict[str, float]]:
    thresholds = np.linspace(0.05, 0.95, 91)
    best_threshold = 0.5
    best_metrics = metrics_at_threshold(prob, true, best_threshold)
    for threshold in thresholds:
        current = metrics_at_threshold(prob, true, float(threshold))
        if current["f1"] > best_metrics["f1"]:
            best_threshold = float(threshold)
            best_metrics = current
    return best_threshold, best_metrics


def classification_metrics(prob: np.ndarray, true: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    default = metrics_at_threshold(prob, true, 0.5)
    selected = metrics_at_threshold(prob, true, threshold)
    result = {
        **default,
        "positive_rate_true": float(np.mean(true)),
        "threshold": 0.5,
        "selected_threshold": threshold,
        "selected_accuracy": selected["accuracy"],
        "selected_precision": selected["precision"],
        "selected_recall": selected["recall"],
        "selected_f1": selected["f1"],
        "selected_positive_rate_pred": selected["positive_rate_pred"],
    }
    try:
        result["roc_auc"] = float(roc_auc_score(true, prob))
        result["pr_auc"] = float(average_precision_score(true, prob))
    except ValueError:
        result["roc_auc"] = float("nan")
        result["pr_auc"] = float("nan")
    return result


def build_loss(loss_name: str, pos_weight: torch.Tensor, gamma: float) -> nn.Module:
    if loss_name == "bce":
        return nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    if loss_name == "focal":
        return FocalLossWithLogits(pos_weight=pos_weight, gamma=gamma)
    raise ValueError(f"Unsupported classifier loss: {loss_name}")


def predict_prob(model: nn.Module, x: np.ndarray, device, batch_size: int) -> np.ndarray:
    model.eval()
    probs = []
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            xb = torch.from_numpy(x[start : start + batch_size]).to(device)
            probs.append(torch.sigmoid(model(xb)).cpu().numpy())
    return np.concatenate(probs)


def train_centralized(args) -> None:
    set_seed(args.seed)
    device = get_training_device()
    print(f"Using device: {device}")
    train_df, val_df, test_df, x_train, y_train, x_val, y_val, x_test, y_test, features, train_end, test_start = prepare_data(
        args.input,
        args.peak_percentile,
        args.client_stats,
    )

    positives = max(float(y_train.sum()), 1.0)
    negatives = max(float(len(y_train) - y_train.sum()), 1.0)
    pos_weight = torch.tensor([negatives / positives], dtype=torch.float32, device=device)

    loader = DataLoader(
        TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)),
        batch_size=args.batch_size,
        shuffle=True,
        pin_memory=device.type == "cuda",
    )
    model = MLP(len(features)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = build_loss(args.loss, pos_weight, args.focal_gamma)

    for epoch in range(1, args.epochs + 1):
        losses = []
        model.train()
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        print(f"epoch={epoch} train_{args.loss}={np.mean(losses):.4f}")

    val_prob = predict_prob(model, x_val, device, args.batch_size)
    selected_threshold, val_best = best_f1_threshold(val_prob, y_val)
    prob = predict_prob(model, x_test, device, args.batch_size)
    result = classification_metrics(prob, y_test, selected_threshold)
    result.update(
        {
            "model": "centralized_peak_mlp",
            "device": str(device),
            "clients": int(train_df["client_id"].nunique()),
            "train_rows": int(len(train_df)),
            "val_rows": int(len(val_df)),
            "test_rows": int(len(test_df)),
            "train_end": str(train_end),
            "test_start": str(test_start),
            "epochs": args.epochs,
            "peak_percentile": args.peak_percentile,
            "client_stats": args.client_stats,
            "feature_count": len(features),
            "seed": args.seed,
            "loss": args.loss,
            "focal_gamma": args.focal_gamma,
            "validation_best_f1": val_best["f1"],
        }
    )
    args.output.parent.mkdir(exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


def local_update(model, x, y, device, epochs, batch_size, lr, pos_weight_value, loss_name, focal_gamma):
    local = copy.deepcopy(model).to(device)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(x), torch.from_numpy(y)),
        batch_size=batch_size,
        shuffle=True,
        pin_memory=device.type == "cuda",
    )
    optimizer = torch.optim.Adam(local.parameters(), lr=lr)
    pos_weight = torch.tensor([pos_weight_value], dtype=torch.float32, device=device)
    loss_fn = build_loss(loss_name, pos_weight, focal_gamma)
    for _ in range(epochs):
        local.train()
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(local(xb), yb)
            loss.backward()
            optimizer.step()
    return local.cpu()


def train_federated(args) -> None:
    set_seed(args.seed)
    device = get_training_device()
    print(f"Using device: {device}")
    train_df, val_df, test_df, x_train, y_train, x_val, y_val, x_test, y_test, features, train_end, test_start = prepare_data(
        args.input,
        args.peak_percentile,
        args.client_stats,
    )

    train_df = train_df.reset_index(drop=True)
    clients = []
    for client_id, idx in train_df.groupby("client_id").groups.items():
        index = np.asarray(list(idx), dtype=np.int64)
        x = x_train[index]
        y = y_train[index]
        positives = max(float(y.sum()), 1.0)
        negatives = max(float(len(y) - y.sum()), 1.0)
        clients.append((client_id, x, y, negatives / positives))

    global_model = MLP(len(features))
    bytes_per_model = model_size_bytes(global_model)
    communication_bytes = 0
    for round_id in range(1, args.rounds + 1):
        local_models = []
        for client_id, x, y, pos_weight_value in clients:
            local = local_update(
                global_model,
                x,
                y,
                device,
                args.local_epochs,
                args.batch_size,
                args.lr,
                pos_weight_value,
                args.loss,
                args.focal_gamma,
            )
            local_models.append((local, len(y)))
            communication_bytes += bytes_per_model * 2
        average_models(global_model, local_models)
        print(f"round={round_id} clients={len(clients)} communication_mb={communication_bytes / 1_000_000:.2f}")

    global_model = global_model.to(device)
    val_prob = predict_prob(global_model, x_val, device, args.batch_size)
    selected_threshold, val_best = best_f1_threshold(val_prob, y_val)
    prob = predict_prob(global_model, x_test, device, args.batch_size)
    result = classification_metrics(prob, y_test, selected_threshold)
    result.update(
        {
            "model": "fedavg_peak_mlp",
            "device": str(device),
            "clients": len(clients),
            "train_rows": int(len(train_df)),
            "val_rows": int(len(val_df)),
            "test_rows": int(len(test_df)),
            "train_end": str(train_end),
            "test_start": str(test_start),
            "rounds": args.rounds,
            "local_epochs": args.local_epochs,
            "communication_mb": communication_bytes / 1_000_000,
            "peak_percentile": args.peak_percentile,
            "client_stats": args.client_stats,
            "feature_count": len(features),
            "seed": args.seed,
            "loss": args.loss,
            "focal_gamma": args.focal_gamma,
            "validation_best_f1": val_best["f1"],
        }
    )
    args.output.parent.mkdir(exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["centralized", "fedavg"], required=True)
    parser.add_argument("--input", type=Path, default=PROCESSED_DIR / "supervised_top100_hourly.csv")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--peak-percentile", type=float, default=90.0)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--local-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--loss", choices=["bce", "focal"], default="focal")
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--client-stats", action="store_true")
    args = parser.parse_args()

    if args.mode == "centralized":
        train_centralized(args)
    else:
        train_federated(args)


if __name__ == "__main__":
    main()
