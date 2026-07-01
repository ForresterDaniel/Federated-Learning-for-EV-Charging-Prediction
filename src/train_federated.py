"""Simulated FedAvg training for next-hour EV charging demand forecasting."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from device import get_training_device
from train_centralized import (
    TARGET,
    MLP,
    add_client_stats,
    add_client_stats_many,
    available_features,
    build_loss,
    chronological_split,
    inverse_transform_target,
    metrics,
    predict,
    set_seed,
    transform_target,
    weighted_loss,
)


ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "processed"
OUTPUT_DIR = ROOT / "outputs"


def model_size_bytes(model: nn.Module) -> int:
    return sum(param.numel() * param.element_size() for param in model.parameters())


def local_update(
    model: nn.Module,
    x: np.ndarray,
    y: np.ndarray,
    device,
    epochs: int,
    batch_size: int,
    loss_name: str,
    proximal_mu: float,
    positive_weight: float,
) -> nn.Module:
    local = copy.deepcopy(model).to(device)
    global_params = [param.detach().clone().to(device) for param in model.parameters()]
    local.train()
    loader = DataLoader(
        TensorDataset(torch.from_numpy(x), torch.from_numpy(y)),
        batch_size=batch_size,
        shuffle=True,
        pin_memory=device.type == "cuda",
    )
    optimizer = torch.optim.Adam(local.parameters(), lr=1e-3)
    loss_fn = build_loss(loss_name)
    for _ in range(epochs):
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            if positive_weight > 1.0:
                loss = weighted_loss(local(xb), yb, loss_name, positive_weight)
            else:
                loss = loss_fn(local(xb), yb)
            if proximal_mu > 0:
                prox = torch.zeros((), device=device)
                for local_param, global_param in zip(local.parameters(), global_params):
                    prox = prox + torch.sum((local_param - global_param) ** 2)
                loss = loss + (proximal_mu / 2.0) * prox
            loss.backward()
            optimizer.step()
    return local.cpu()


def average_models(global_model: nn.Module, local_models: list[tuple[nn.Module, int]]) -> None:
    total_rows = sum(rows for _, rows in local_models)
    state = global_model.state_dict()
    for key in state:
        state[key] = sum(model.state_dict()[key] * (rows / total_rows) for model, rows in local_models)
    global_model.load_state_dict(state)


def train(
    input_path: Path,
    rounds: int,
    local_epochs: int,
    batch_size: int,
    output_path: Path,
    target_transform: str,
    seed: int,
    loss_name: str,
    use_client_stats: bool,
    client_split: str,
    model_output: Path | None,
    proximal_mu: float,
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

    mean = train_df[features].to_numpy(np.float32).mean(axis=0)
    std = train_df[features].to_numpy(np.float32).std(axis=0)
    std[std == 0] = 1

    train_x_all = ((train_df[features].to_numpy(np.float32) - mean) / std).astype(np.float32)
    train_y_all = transform_target(train_df[TARGET].to_numpy(np.float32), target_transform).astype(np.float32)
    clients = []
    if client_split == "non_iid":
        train_df = train_df.reset_index(drop=True)
        for client_id, idx in train_df.groupby("client_id").groups.items():
            index = np.asarray(list(idx), dtype=np.int64)
            clients.append((client_id, train_x_all[index], train_y_all[index]))
    elif client_split == "iid":
        rng = np.random.default_rng(seed)
        indices = rng.permutation(len(train_df))
        real_client_count = train_df["client_id"].nunique()
        for client_index, part in enumerate(np.array_split(indices, real_client_count), start=1):
            clients.append((f"iid_{client_index}", train_x_all[part], train_y_all[part]))
    else:
        raise ValueError(f"Unsupported client split: {client_split}")

    global_model = MLP(len(features))
    bytes_per_model = model_size_bytes(global_model)
    communication_bytes = 0
    x_val = ((val_df[features].to_numpy(np.float32) - mean) / std).astype(np.float32)
    y_val = np.clip(val_df[TARGET].to_numpy(np.float32), 0, None)
    best_state = None
    best_val_mae = float("inf")
    history = []

    for round_id in range(1, rounds + 1):
        local_models = []
        for client_id, x, y in clients:
            local = local_update(global_model, x, y, device, local_epochs, batch_size, loss_name, proximal_mu, positive_weight)
            local_models.append((local, len(y)))
            communication_bytes += bytes_per_model * 2
        average_models(global_model, local_models)
        eval_model = global_model.to(device)
        val_pred = predict(eval_model, x_val, device, batch_size, target_transform)
        val_metrics = metrics(val_pred, y_val)
        global_model = eval_model.cpu()
        row = {
            "round": round_id,
            "communication_mb": communication_bytes / 1_000_000,
            **{f"val_{k}": v for k, v in val_metrics.items()},
        }
        history.append(row)
        if val_metrics["mae"] < best_val_mae:
            best_val_mae = val_metrics["mae"]
            best_state = {k: v.detach().cpu().clone() for k, v in global_model.state_dict().items()}
        print(
            f"round={round_id} clients={len(clients)} "
            f"communication_mb={communication_bytes / 1_000_000:.2f} val_mae={val_metrics['mae']:.4f}"
        )

    x_test = ((test_df[features].to_numpy(np.float32) - mean) / std).astype(np.float32)
    y_test = test_df[TARGET].to_numpy(np.float32)
    y_test = np.clip(y_test, 0, None)

    if best_state is not None:
        global_model.load_state_dict(best_state)
    if model_output is not None:
        model_output.parent.mkdir(exist_ok=True)
        torch.save(
            {
                "state_dict": global_model.state_dict(),
                "features": features,
                "feature_mean": mean,
                "feature_std": std,
                "target_transform": target_transform,
                "loss": loss_name,
                "client_stats": use_client_stats,
                "client_split": client_split,
                "best_round": min(history, key=lambda row: row["val_mae"])["round"] if history else None,
            },
            model_output,
        )
    global_model = global_model.to(device)
    pred = predict(global_model, x_test, device, batch_size, target_transform)
    result = metrics(pred, y_test)
    result.update(
        {
            "model": "fedavg_mlp",
            "device": str(device),
            "clients": len(clients),
            "client_split": client_split,
            "train_rows": int(len(train_df)),
            "val_rows": int(len(val_df)),
            "test_rows": int(len(test_df)),
            "train_end": str(train_end),
            "test_start": str(test_start),
            "rounds": rounds,
            "best_round": min(history, key=lambda row: row["val_mae"])["round"] if history else None,
            "best_val_mae": best_val_mae,
            "local_epochs": local_epochs,
            "communication_mb": communication_bytes / 1_000_000,
            "target_transform": target_transform,
            "seed": seed,
            "loss": loss_name,
            "client_stats": use_client_stats,
            "feature_count": len(features),
            "feature_set": feature_set,
            "positive_weight": positive_weight,
            "proximal_mu": proximal_mu,
            "history": history,
            "selected_communication_mb": (
                min(history, key=lambda row: row["val_mae"])["communication_mb"] if history else None
            ),
            "model_output": str(model_output) if model_output else "",
        }
    )

    output_path.parent.mkdir(exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=PROCESSED_DIR / "supervised_top50_hourly.csv")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--local-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR / "fedavg_metrics.json")
    parser.add_argument("--target-transform", choices=["raw", "log1p"], default="raw")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--loss", choices=["mse", "smoothl1"], default="mse")
    parser.add_argument("--client-stats", action="store_true")
    parser.add_argument("--client-split", choices=["non_iid", "iid"], default="non_iid")
    parser.add_argument("--model-output", type=Path, default=None)
    parser.add_argument("--proximal-mu", type=float, default=0.0)
    parser.add_argument("--feature-set", choices=["base", "calendar", "context", "all"], default="all")
    parser.add_argument("--positive-weight", type=float, default=1.0)
    args = parser.parse_args()
    train(
        args.input,
        args.rounds,
        args.local_epochs,
        args.batch_size,
        args.output,
        args.target_transform,
        args.seed,
        args.loss,
        args.client_stats,
        args.client_split,
        args.model_output,
        args.proximal_mu,
        args.feature_set,
        args.positive_weight,
    )


if __name__ == "__main__":
    main()
