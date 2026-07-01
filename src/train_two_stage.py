"""Two-stage EV demand forecasting.

Stage 1 predicts whether the next hour has any charging demand.
Stage 2 predicts demand conditional on the next hour being active.
The final expected demand is P(active) * E(kWh | active).
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_fscore_support, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from device import get_training_device
from train_centralized import (
    MLP,
    TARGET,
    add_client_stats_many,
    available_features,
    chronological_split,
    inverse_transform_target,
    metrics,
    predict,
    set_seed,
    transform_target,
)


ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "processed"
OUTPUT_DIR = ROOT / "outputs"
FIGURE_DIR = ROOT / "Research_Results" / "figures"
TABLE_DIR = ROOT / "Research_Results" / "tables"


class BinaryMLP(nn.Module):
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


def model_size_bytes(model: nn.Module) -> int:
    return sum(param.numel() * param.element_size() for param in model.parameters())


def prepare_data(input_path: Path, feature_set: str, use_client_stats: bool) -> dict:
    data = pd.read_csv(input_path, parse_dates=["time_bucket"], dtype={"client_id": str, "site_name": str}, low_memory=False)
    train_df, val_df, test_df, train_end, test_start = chronological_split(data)
    features = available_features(data, feature_set)
    if use_client_stats:
        train_df, (val_df, test_df), features = add_client_stats_many(train_df, [val_df, test_df], features)

    mean = train_df[features].to_numpy(np.float32).mean(axis=0)
    std = train_df[features].to_numpy(np.float32).std(axis=0)
    std[std == 0] = 1

    def xy(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = ((frame[features].to_numpy(np.float32) - mean) / std).astype(np.float32)
        y_raw = np.clip(frame[TARGET].to_numpy(np.float32), 0, None)
        y_active = (y_raw > 1e-6).astype(np.float32)
        return x, y_raw, y_active

    x_train, y_train_raw, y_train_active = xy(train_df)
    x_val, y_val_raw, y_val_active = xy(val_df)
    x_test, y_test_raw, y_test_active = xy(test_df)

    return {
        "train_df": train_df,
        "val_df": val_df,
        "test_df": test_df,
        "features": features,
        "mean": mean,
        "std": std,
        "train_end": train_end,
        "test_start": test_start,
        "x_train": x_train,
        "y_train_raw": y_train_raw,
        "y_train_active": y_train_active,
        "x_val": x_val,
        "y_val_raw": y_val_raw,
        "y_val_active": y_val_active,
        "x_test": x_test,
        "y_test_raw": y_test_raw,
        "y_test_active": y_test_active,
    }


def classifier_metrics(prob: np.ndarray, y_true: np.ndarray) -> dict[str, float]:
    pred = prob >= 0.5
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, pred, average="binary", zero_division=0)
    cm = confusion_matrix(y_true, pred, labels=[0, 1])
    return {
        "roc_auc": float(roc_auc_score(y_true, prob)) if len(np.unique(y_true)) > 1 else float("nan"),
        "pr_auc": float(average_precision_score(y_true, prob)) if len(np.unique(y_true)) > 1 else float("nan"),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "tn": int(cm[0, 0]),
        "fp": int(cm[0, 1]),
        "fn": int(cm[1, 0]),
        "tp": int(cm[1, 1]),
    }


def demand_diagnostics(pred: np.ndarray, y_true: np.ndarray) -> dict[str, float]:
    out = metrics(pred, y_true)
    active = y_true > 1e-6
    zero = ~active
    active_error = pred[active] - y_true[active]
    out.update(
        {
            "active_mae": float(np.mean(np.abs(active_error))),
            "active_rmse": float(np.sqrt(np.mean(active_error**2))),
            "active_mean_actual": float(np.mean(y_true[active])),
            "active_mean_predicted": float(np.mean(pred[active])),
            "zero_mean_predicted": float(np.mean(pred[zero])),
        }
    )
    return out


def predict_classifier(model: nn.Module, x: np.ndarray, device, batch_size: int) -> np.ndarray:
    model.eval()
    probs = []
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            xb = torch.from_numpy(x[start : start + batch_size]).to(device)
            probs.append(torch.sigmoid(model(xb)).cpu().numpy())
    return np.concatenate(probs)


def train_classifier_centralized(data: dict, epochs: int, batch_size: int, device) -> tuple[BinaryMLP, list[dict]]:
    x_train = data["x_train"]
    y_train = data["y_train_active"]
    x_val = data["x_val"]
    y_val = data["y_val_active"]
    pos = max(float(y_train.sum()), 1.0)
    neg = max(float(len(y_train) - y_train.sum()), 1.0)
    pos_weight = torch.tensor([neg / pos], device=device)
    model = BinaryMLP(x_train.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    loader = DataLoader(TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)), batch_size=batch_size, shuffle=True, pin_memory=device.type == "cuda")
    best_state = None
    best_pr_auc = -1.0
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        prob = predict_classifier(model, x_val, device, batch_size)
        cls = classifier_metrics(prob, y_val)
        history.append({"epoch": epoch, "loss": float(np.mean(losses)), **{f"val_active_{k}": v for k, v in cls.items()}})
        print(f"classifier epoch={epoch} loss={np.mean(losses):.4f} val_pr_auc={cls['pr_auc']:.4f} val_f1={cls['f1']:.4f}")
        if cls["pr_auc"] > best_pr_auc:
            best_pr_auc = cls["pr_auc"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def train_regressor_centralized(data: dict, epochs: int, batch_size: int, device) -> tuple[MLP, list[dict]]:
    active_train = data["y_train_raw"] > 1e-6
    active_val = data["y_val_raw"] > 1e-6
    x_train = data["x_train"][active_train]
    y_train = transform_target(data["y_train_raw"][active_train], "log1p").astype(np.float32)
    x_val = data["x_val"][active_val]
    y_val = data["y_val_raw"][active_val]
    model = MLP(x_train.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.SmoothL1Loss()
    loader = DataLoader(TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)), batch_size=batch_size, shuffle=True, pin_memory=device.type == "cuda")
    best_state = None
    best_val_mae = float("inf")
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        pred = predict(model, x_val, device, batch_size, "log1p")
        val_metrics = metrics(pred, y_val)
        history.append({"epoch": epoch, "loss": float(np.mean(losses)), **{f"val_active_{k}": v for k, v in val_metrics.items()}})
        print(f"regressor epoch={epoch} loss={np.mean(losses):.4f} val_active_mae={val_metrics['mae']:.4f}")
        if val_metrics["mae"] < best_val_mae:
            best_val_mae = val_metrics["mae"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def local_classifier_update(model: nn.Module, x: np.ndarray, y: np.ndarray, pos_weight: float, device, batch_size: int, proximal_mu: float) -> nn.Module:
    local = copy.deepcopy(model).to(device)
    global_params = [param.detach().clone().to(device) for param in model.parameters()]
    optimizer = torch.optim.Adam(local.parameters(), lr=1e-3)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], device=device))
    loader = DataLoader(TensorDataset(torch.from_numpy(x), torch.from_numpy(y)), batch_size=batch_size, shuffle=True, pin_memory=device.type == "cuda")
    local.train()
    for xb, yb in loader:
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(local(xb), yb)
        if proximal_mu > 0:
            prox = torch.zeros((), device=device)
            for local_param, global_param in zip(local.parameters(), global_params):
                prox = prox + torch.sum((local_param - global_param) ** 2)
            loss = loss + (proximal_mu / 2.0) * prox
        loss.backward()
        optimizer.step()
    return local.cpu()


def local_regressor_update(model: nn.Module, x: np.ndarray, y: np.ndarray, device, batch_size: int, proximal_mu: float) -> nn.Module:
    local = copy.deepcopy(model).to(device)
    global_params = [param.detach().clone().to(device) for param in model.parameters()]
    optimizer = torch.optim.Adam(local.parameters(), lr=1e-3)
    loss_fn = nn.SmoothL1Loss()
    loader = DataLoader(TensorDataset(torch.from_numpy(x), torch.from_numpy(y)), batch_size=batch_size, shuffle=True, pin_memory=device.type == "cuda")
    local.train()
    for xb, yb in loader:
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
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


def train_classifier_federated(data: dict, rounds: int, batch_size: int, device, proximal_mu: float) -> tuple[BinaryMLP, list[dict], float]:
    train_df = data["train_df"].reset_index(drop=True)
    x_all = data["x_train"]
    y_all = data["y_train_active"]
    pos = max(float(y_all.sum()), 1.0)
    neg = max(float(len(y_all) - y_all.sum()), 1.0)
    pos_weight = neg / pos
    clients = []
    for client_id, idx in train_df.groupby("client_id").groups.items():
        index = np.asarray(list(idx), dtype=np.int64)
        clients.append((client_id, x_all[index], y_all[index]))
    global_model = BinaryMLP(x_all.shape[1])
    bytes_per_model = model_size_bytes(global_model)
    communication = 0
    best_state = None
    best_pr_auc = -1.0
    history = []
    for round_id in range(1, rounds + 1):
        locals_ = []
        for _, x, y in clients:
            local = local_classifier_update(global_model, x, y, pos_weight, device, batch_size, proximal_mu)
            locals_.append((local, len(y)))
            communication += bytes_per_model * 2
        average_models(global_model, locals_)
        eval_model = global_model.to(device)
        prob = predict_classifier(eval_model, data["x_val"], device, batch_size)
        cls = classifier_metrics(prob, data["y_val_active"])
        global_model = eval_model.cpu()
        row = {"round": round_id, "communication_mb": communication / 1_000_000, **{f"val_active_{k}": v for k, v in cls.items()}}
        history.append(row)
        print(f"classifier round={round_id} val_pr_auc={cls['pr_auc']:.4f} val_f1={cls['f1']:.4f}")
        if cls["pr_auc"] > best_pr_auc:
            best_pr_auc = cls["pr_auc"]
            best_state = {k: v.detach().cpu().clone() for k, v in global_model.state_dict().items()}
    if best_state is not None:
        global_model.load_state_dict(best_state)
    return global_model, history, communication / 1_000_000


def train_regressor_federated(data: dict, rounds: int, batch_size: int, device, proximal_mu: float) -> tuple[MLP, list[dict], float]:
    train_df = data["train_df"].reset_index(drop=True)
    x_all = data["x_train"]
    y_raw = data["y_train_raw"]
    y_all = transform_target(y_raw, "log1p").astype(np.float32)
    clients = []
    for client_id, idx in train_df.groupby("client_id").groups.items():
        index = np.asarray(list(idx), dtype=np.int64)
        index = index[y_raw[index] > 1e-6]
        if len(index) > 0:
            clients.append((client_id, x_all[index], y_all[index]))
    global_model = MLP(x_all.shape[1])
    bytes_per_model = model_size_bytes(global_model)
    communication = 0
    best_state = None
    best_val_mae = float("inf")
    history = []
    active_val = data["y_val_raw"] > 1e-6
    for round_id in range(1, rounds + 1):
        locals_ = []
        for _, x, y in clients:
            local = local_regressor_update(global_model, x, y, device, batch_size, proximal_mu)
            locals_.append((local, len(y)))
            communication += bytes_per_model * 2
        average_models(global_model, locals_)
        eval_model = global_model.to(device)
        pred = predict(eval_model, data["x_val"][active_val], device, batch_size, "log1p")
        val_metrics = metrics(pred, data["y_val_raw"][active_val])
        global_model = eval_model.cpu()
        row = {"round": round_id, "communication_mb": communication / 1_000_000, **{f"val_active_{k}": v for k, v in val_metrics.items()}}
        history.append(row)
        print(f"regressor round={round_id} val_active_mae={val_metrics['mae']:.4f}")
        if val_metrics["mae"] < best_val_mae:
            best_val_mae = val_metrics["mae"]
            best_state = {k: v.detach().cpu().clone() for k, v in global_model.state_dict().items()}
    if best_state is not None:
        global_model.load_state_dict(best_state)
    return global_model, history, communication / 1_000_000


def evaluate_two_stage(
    classifier: nn.Module,
    regressor: nn.Module,
    data: dict,
    batch_size: int,
    device,
    mode: str,
    classifier_history: list[dict],
    regressor_history: list[dict],
    communication_mb: float,
) -> dict:
    classifier = classifier.to(device)
    regressor = regressor.to(device)
    prob = predict_classifier(classifier, data["x_test"], device, batch_size)
    positive_pred = predict(regressor, data["x_test"], device, batch_size, "log1p")
    expected = prob * positive_pred
    result = demand_diagnostics(expected, data["y_test_raw"])
    result.update(
        {
            "model": f"two_stage_{mode}",
            "classifier": classifier_metrics(prob, data["y_test_active"]),
            "positive_regressor_active_only": metrics(positive_pred[data["y_test_active"] > 0], data["y_test_raw"][data["y_test_active"] > 0]),
            "feature_count": len(data["features"]),
            "train_rows": int(len(data["train_df"])),
            "test_rows": int(len(data["test_df"])),
            "active_train_rows": int(data["y_train_active"].sum()),
            "active_test_rows": int(data["y_test_active"].sum()),
            "train_end": str(data["train_end"]),
            "test_start": str(data["test_start"]),
            "classifier_history": classifier_history,
            "regressor_history": regressor_history,
            "communication_mb": communication_mb,
        }
    )
    return result


def save_plots(results: dict[str, dict]) -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(
        [
            {
                "run": name,
                "mae": row["mae"],
                "rmse": row["rmse"],
                "mape_nonzero": row["mape_nonzero"],
                "active_mae": row["active_mae"],
                "active_mean_actual": row["active_mean_actual"],
                "active_mean_predicted": row["active_mean_predicted"],
                "classifier_pr_auc": row["classifier"]["pr_auc"],
                "classifier_f1": row["classifier"]["f1"],
                "communication_mb": row["communication_mb"],
            }
            for name, row in results.items()
        ]
    )
    summary.to_csv(TABLE_DIR / "two_stage_summary_seed42.csv", index=False)

    metrics_to_plot = ["mae", "active_mae", "classifier_pr_auc"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    for axis, metric_name in zip(axes, metrics_to_plot):
        axis.bar(summary["run"], summary[metric_name], color=["#4C78A8", "#F58518"])
        axis.set_title(metric_name)
        axis.tick_params(axis="x", rotation=15)
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "two_stage_model_comparison_seed42.png", dpi=180)
    plt.close()

    plt.figure(figsize=(7, 4.8))
    x = np.arange(len(summary))
    width = 0.35
    plt.bar(x - width / 2, summary["active_mean_actual"], width=width, label="Actual active-hour mean", color="#4C78A8")
    plt.bar(x + width / 2, summary["active_mean_predicted"], width=width, label="Two-stage predicted active-hour mean", color="#F58518")
    plt.xticks(x, summary["run"], rotation=15, ha="right")
    plt.ylabel("Mean demand during active test hours (kWh)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "two_stage_active_hour_mean_seed42.png", dpi=180)
    plt.close()


def run(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = get_training_device()
    print(f"Using device: {device}")
    data = prepare_data(args.input, args.feature_set, args.client_stats)
    results = {}

    if args.mode in {"centralized", "both"}:
        print("Training centralized two-stage model")
        classifier, classifier_history = train_classifier_centralized(data, args.epochs, args.batch_size, device)
        regressor, regressor_history = train_regressor_centralized(data, args.epochs, args.batch_size, device)
        results["Two-stage centralized"] = evaluate_two_stage(
            classifier, regressor, data, args.batch_size, device, "centralized", classifier_history, regressor_history, 0.0
        )

    if args.mode in {"federated", "both"}:
        print("Training FedProx two-stage model")
        classifier, classifier_history, cls_comm = train_classifier_federated(data, args.rounds, args.batch_size, device, args.proximal_mu)
        regressor, regressor_history, reg_comm = train_regressor_federated(data, args.rounds, args.batch_size, device, args.proximal_mu)
        results["Two-stage FedProx"] = evaluate_two_stage(
            classifier, regressor, data, args.batch_size, device, "fedprox", classifier_history, regressor_history, cls_comm + reg_comm
        )

    args.output.parent.mkdir(exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    save_plots(results)
    print(json.dumps(results, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=PROCESSED_DIR / "supervised_top100_context_hourly.csv")
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR / "two_stage_seed42.json")
    parser.add_argument("--mode", choices=["centralized", "federated", "both"], default="both")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--feature-set", choices=["base", "calendar", "context", "all"], default="base")
    parser.add_argument("--client-stats", action="store_true")
    parser.add_argument("--proximal-mu", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
