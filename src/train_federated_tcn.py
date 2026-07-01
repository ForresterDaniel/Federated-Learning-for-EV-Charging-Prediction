"""Small FedAvg experiment using the TCN sequence model."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from device import get_training_device
from train_centralized import inverse_transform_target, metrics, set_seed, transform_target
from train_federated import average_models, model_size_bytes
from train_tcn import SEQUENCE_FEATURES, TARGET, TCNRegressor, chronological_split


ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "processed"
OUTPUT_DIR = ROOT / "outputs"


class ClientSequenceDataset(Dataset):
    def __init__(
        self,
        group: pd.DataFrame,
        features: list[str],
        window: int,
        mean: np.ndarray,
        std: np.ndarray,
        target_transform: str,
        stride: int,
        max_sequences: int | None = None,
        seed: int = 42,
    ) -> None:
        group = group.sort_values("time_bucket")
        self.x = ((group[features].to_numpy(np.float32) - mean) / std).astype(np.float32)
        self.y = transform_target(group[TARGET].to_numpy(np.float32), target_transform).astype(np.float32)
        self.window = window
        self.positions = list(range(window - 1, len(group), stride))
        if max_sequences is not None and len(self.positions) > max_sequences:
            rng = np.random.default_rng(seed)
            idx = rng.choice(len(self.positions), size=max_sequences, replace=False)
            self.positions = [self.positions[int(i)] for i in idx]

    def __len__(self) -> int:
        return len(self.positions)

    def __getitem__(self, idx: int):
        pos = self.positions[idx]
        start = pos - self.window + 1
        return torch.from_numpy(self.x[start : pos + 1].T), torch.tensor(self.y[pos], dtype=torch.float32)


def evaluate(model, datasets, device, batch_size: int, target_transform: str) -> dict[str, float]:
    model.eval()
    preds = []
    trues = []
    with torch.no_grad():
        for dataset in datasets:
            loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
            for xb, yb in loader:
                xb = xb.to(device)
                preds.append(model(xb).cpu().numpy())
                trues.append(yb.numpy())
    pred = inverse_transform_target(np.concatenate(preds), target_transform)
    true = inverse_transform_target(np.concatenate(trues), target_transform)
    return metrics(pred, true)


def local_update(model, dataset, device, batch_size: int, local_epochs: int, lr: float, loss_name: str):
    local = copy.deepcopy(model).to(device)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=device.type == "cuda")
    optimizer = torch.optim.AdamW(local.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.SmoothL1Loss() if loss_name == "smoothl1" else nn.MSELoss()
    for _ in range(local_epochs):
        local.train()
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(local(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(local.parameters(), 1.0)
            optimizer.step()
    return local.cpu()


def build_client_datasets(frame, features, window, mean, std, target_transform, stride, max_per_client, seed):
    datasets = []
    for client_id, group in frame.groupby("client_id", sort=False):
        ds = ClientSequenceDataset(
            group,
            features,
            window,
            mean,
            std,
            target_transform,
            stride,
            max_per_client,
            seed,
        )
        if len(ds) > 0:
            datasets.append((client_id, ds))
    return datasets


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
    mean = train_df[features].to_numpy(np.float32).mean(axis=0)
    std = train_df[features].to_numpy(np.float32).std(axis=0)
    std[std == 0] = 1

    train_clients = build_client_datasets(
        train_df,
        features,
        args.window,
        mean,
        std,
        args.target_transform,
        args.train_stride,
        args.max_sequences_per_client,
        args.seed,
    )
    val_clients = build_client_datasets(
        val_df,
        features,
        args.window,
        mean,
        std,
        args.target_transform,
        args.eval_stride,
        None,
        args.seed,
    )
    test_clients = build_client_datasets(
        test_df,
        features,
        args.window,
        mean,
        std,
        args.target_transform,
        args.eval_stride,
        None,
        args.seed,
    )
    print(
        f"clients train={len(train_clients)} val={len(val_clients)} test={len(test_clients)} "
        f"train_sequences={sum(len(ds) for _, ds in train_clients):,}"
    )

    global_model = TCNRegressor(len(features), args.channels, args.levels, args.dropout)
    bytes_per_model = model_size_bytes(global_model)
    communication_bytes = 0
    best_state = None
    best_val_mae = float("inf")
    history = []

    for round_id in range(1, args.rounds + 1):
        local_models = []
        for client_id, dataset in train_clients:
            local = local_update(global_model, dataset, device, args.batch_size, args.local_epochs, args.lr, args.loss)
            local_models.append((local, len(dataset)))
            communication_bytes += bytes_per_model * 2
        average_models(global_model, local_models)
        eval_model = global_model.to(device)
        val_metrics = evaluate(eval_model, [ds for _, ds in val_clients], device, args.batch_size, args.target_transform)
        global_model = eval_model.cpu()
        row = {
            "round": round_id,
            "communication_mb": communication_bytes / 1_000_000,
            **{f"val_{key}": value for key, value in val_metrics.items()},
        }
        history.append(row)
        if val_metrics["mae"] < best_val_mae:
            best_val_mae = val_metrics["mae"]
            best_state = {key: value.detach().cpu().clone() for key, value in global_model.state_dict().items()}
        print(f"round={round_id} communication_mb={communication_bytes / 1_000_000:.2f} val_mae={val_metrics['mae']:.4f}")

    if best_state is not None:
        global_model.load_state_dict(best_state)
    global_model = global_model.to(device)
    test_metrics = evaluate(global_model, [ds for _, ds in test_clients], device, args.batch_size, args.target_transform)
    best_round = min(history, key=lambda row: row["val_mae"])["round"] if history else None
    selected_communication = min(history, key=lambda row: row["val_mae"])["communication_mb"] if history else None

    result = {
        **test_metrics,
        "model": "fedavg_tcn_regressor",
        "device": str(device),
        "clients": len(train_clients),
        "train_sequences": int(sum(len(ds) for _, ds in train_clients)),
        "val_sequences": int(sum(len(ds) for _, ds in val_clients)),
        "test_sequences": int(sum(len(ds) for _, ds in test_clients)),
        "train_end": str(train_end),
        "test_start": str(test_start),
        "features": features,
        "feature_count": len(features),
        "window": args.window,
        "rounds": args.rounds,
        "best_round": best_round,
        "best_val_mae": best_val_mae,
        "communication_mb": communication_bytes / 1_000_000,
        "selected_communication_mb": selected_communication,
        "local_epochs": args.local_epochs,
        "channels": args.channels,
        "levels": args.levels,
        "loss": args.loss,
        "target_transform": args.target_transform,
        "seed": args.seed,
        "history": history,
    }

    args.output.parent.mkdir(exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    if args.model_output:
        args.model_output.parent.mkdir(exist_ok=True)
        torch.save(
            {
                "state_dict": global_model.state_dict(),
                "features": features,
                "feature_mean": mean,
                "feature_std": std,
                "config": result,
            },
            args.model_output,
        )
    print(json.dumps(result, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=PROCESSED_DIR / "supervised_top50_hourly.csv")
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR / "fedavg_tcn_metrics.json")
    parser.add_argument("--model-output", type=Path, default=None)
    parser.add_argument("--window", type=int, default=72)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--local-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--channels", type=int, default=32)
    parser.add_argument("--levels", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--loss", choices=["mse", "smoothl1"], default="smoothl1")
    parser.add_argument("--target-transform", choices=["raw", "log1p"], default="log1p")
    parser.add_argument("--train-stride", type=int, default=6)
    parser.add_argument("--eval-stride", type=int, default=6)
    parser.add_argument("--max-sequences-per-client", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()

