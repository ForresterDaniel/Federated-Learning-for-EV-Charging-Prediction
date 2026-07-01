"""Personalized two-stage federated EV demand forecasting.

This keeps the active-hour classifier federated, but trains one positive-demand
regressor per client. The intent is to handle sparse, non-IID station behaviour
without averaging all positive-demand regressors into a weak global model.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from device import get_training_device
from train_centralized import MLP, TARGET, metrics, predict, transform_target
from train_two_stage import (
    classifier_metrics,
    demand_diagnostics,
    prepare_data,
    predict_classifier,
    set_seed,
    train_classifier_federated,
)


ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "processed"
OUTPUT_DIR = ROOT / "outputs"
TABLE_DIR = ROOT / "Research_Results" / "tables"
FIGURE_DIR = ROOT / "Research_Results" / "figures"


def train_one_local_regressor(
    x: np.ndarray,
    y_raw: np.ndarray,
    input_dim: int,
    device,
    epochs: int,
    batch_size: int,
) -> MLP:
    model = MLP(input_dim).to(device)
    if len(y_raw) == 0:
        return model.cpu()

    y = transform_target(y_raw, "log1p").astype(np.float32)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(x), torch.from_numpy(y)),
        batch_size=min(batch_size, max(1, len(y))),
        shuffle=True,
        pin_memory=device.type == "cuda",
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.SmoothL1Loss()
    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
    return model.cpu()


def train_personal_regressors(data: dict, epochs: int, batch_size: int, device) -> dict[str, MLP]:
    train_df = data["train_df"].reset_index(drop=True)
    x_all = data["x_train"]
    y_all = data["y_train_raw"]
    models = {}
    input_dim = x_all.shape[1]
    for index, (client_id, idx) in enumerate(train_df.groupby("client_id", sort=False).groups.items(), start=1):
        row_index = np.asarray(list(idx), dtype=np.int64)
        active_index = row_index[y_all[row_index] > 1e-6]
        models[client_id] = train_one_local_regressor(
            x_all[active_index],
            y_all[active_index],
            input_dim,
            device,
            epochs,
            batch_size,
        )
        if index % 10 == 0:
            print(f"trained local positive regressors for {index} clients")
    return models


def predict_personal_regressors(
    models: dict[str, MLP],
    frame: pd.DataFrame,
    x: np.ndarray,
    device,
    batch_size: int,
) -> np.ndarray:
    out = np.zeros(len(frame), dtype=np.float32)
    indexed = frame.reset_index(drop=True)
    for client_id, idx in indexed.groupby("client_id", sort=False).groups.items():
        if client_id not in models:
            continue
        row_index = np.asarray(list(idx), dtype=np.int64)
        model = models[client_id].to(device)
        out[row_index] = predict(model, x[row_index], device, batch_size, "log1p")
        models[client_id] = model.cpu()
    return out


def tune_threshold(prob: np.ndarray, positive_pred: np.ndarray, y_true: np.ndarray) -> tuple[float, float]:
    best_threshold = 0.5
    best_mae = float("inf")
    for threshold in np.linspace(0.05, 0.95, 19):
        pred = np.where(prob >= threshold, positive_pred, 0.0)
        mae = metrics(pred, y_true)["mae"]
        if mae < best_mae:
            best_mae = mae
            best_threshold = float(threshold)
    return best_threshold, best_mae


def tune_active_threshold(prob: np.ndarray, positive_pred: np.ndarray, y_true: np.ndarray) -> tuple[float, float]:
    active = y_true > 1e-6
    best_threshold = 0.5
    best_mae = float("inf")
    for threshold in np.linspace(0.05, 0.95, 19):
        pred = np.where(prob >= threshold, positive_pred, 0.0)
        active_error = pred[active] - y_true[active]
        mae = float(np.mean(np.abs(active_error)))
        if mae < best_mae:
            best_mae = mae
            best_threshold = float(threshold)
    return best_threshold, best_mae


def evaluate_outputs(
    y_true: np.ndarray,
    y_active: np.ndarray,
    prob: np.ndarray,
    positive_pred: np.ndarray,
    threshold: float,
) -> dict[str, dict]:
    expected = prob * positive_pred
    thresholded = np.where(prob >= threshold, positive_pred, 0.0)
    return {
        "expected_value": {
            **demand_diagnostics(expected, y_true),
            "classifier": classifier_metrics(prob, y_active),
        },
        "thresholded": {
            **demand_diagnostics(thresholded, y_true),
            "classifier": classifier_metrics(prob, y_active),
            "threshold": threshold,
        },
        "positive_regressor_active_only": metrics(positive_pred[y_active > 0], y_true[y_active > 0]),
    }


def add_active_threshold_output(
    outputs: dict[str, dict],
    y_true: np.ndarray,
    y_active: np.ndarray,
    prob: np.ndarray,
    positive_pred: np.ndarray,
    threshold: float,
) -> None:
    pred = np.where(prob >= threshold, positive_pred, 0.0)
    outputs["active_thresholded"] = {
        **demand_diagnostics(pred, y_true),
        "classifier": classifier_metrics(prob, y_active),
        "threshold": threshold,
    }


def write_plots(result: dict) -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    for output_name in ["expected_value", "thresholded", "active_thresholded"]:
        row = result["test"][output_name]
        rows.append(
            {
                "run": f"Personalized two-stage {output_name}",
                "mae": row["mae"],
                "rmse": row["rmse"],
                "mape_nonzero": row["mape_nonzero"],
                "active_mae": row["active_mae"],
                "active_mean_predicted": row["active_mean_predicted"],
                "zero_mean_predicted": row["zero_mean_predicted"],
                "classifier_pr_auc": row["classifier"]["pr_auc"],
                "classifier_f1": row["classifier"]["f1"],
                "threshold": row.get("threshold"),
                "communication_mb": result["communication_mb"],
            }
        )
    summary = pd.DataFrame(rows)
    summary.to_csv(TABLE_DIR / "personalized_two_stage_seed42.csv", index=False)

    compare_paths = [
        TABLE_DIR / "single_stage_vs_two_stage_seed42.csv",
        TABLE_DIR / "personalized_two_stage_seed42.csv",
    ]
    frames = [pd.read_csv(path) for path in compare_paths if path.exists()]
    if frames:
        comparison = pd.concat(frames, ignore_index=True, sort=False)
        comparison.to_csv(TABLE_DIR / "all_methodology_comparison_seed42.csv", index=False)
        plot_frame = comparison[
            comparison["run"].isin(
                [
                    "Single-stage FedProx",
                    "Two-stage FedProx",
                    "Personalized two-stage expected_value",
                    "Personalized two-stage thresholded",
                ]
            )
        ].copy()
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.8))
        for axis, metric_name, title in [
            (axes[0], "mae", "Overall MAE"),
            (axes[1], "active_mae", "Active-hour MAE"),
            (axes[2], "active_mean_predicted", "Active-hour mean prediction"),
        ]:
            axis.bar(plot_frame["run"], plot_frame[metric_name], color=["#4C78A8", "#F58518", "#72B7B2", "#54A24B"])
            axis.set_title(title)
            axis.tick_params(axis="x", rotation=25)
        plt.tight_layout()
        plt.savefig(FIGURE_DIR / "personalized_two_stage_comparison_seed42.png", dpi=180)
        plt.close()


def run(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = get_training_device()
    print(f"Using device: {device}")
    data = prepare_data(args.input, args.feature_set, args.client_stats)

    print("Training federated active-hour classifier")
    classifier, classifier_history, classifier_comm = train_classifier_federated(
        data, args.rounds, args.batch_size, device, args.proximal_mu
    )

    print("Training personalized local positive-demand regressors")
    personal_regressors = train_personal_regressors(data, args.local_epochs, args.batch_size, device)
    regressor_comm = 0.0

    classifier = classifier.to(device)
    val_prob = predict_classifier(classifier, data["x_val"], device, args.batch_size)
    test_prob = predict_classifier(classifier, data["x_test"], device, args.batch_size)
    classifier = classifier.cpu()

    val_positive = predict_personal_regressors(personal_regressors, data["val_df"], data["x_val"], device, args.batch_size)
    test_positive = predict_personal_regressors(personal_regressors, data["test_df"], data["x_test"], device, args.batch_size)
    threshold, val_mae = tune_threshold(val_prob, val_positive, data["y_val_raw"])
    active_threshold, active_val_mae = tune_active_threshold(val_prob, val_positive, data["y_val_raw"])

    val_outputs = evaluate_outputs(data["y_val_raw"], data["y_val_active"], val_prob, val_positive, threshold)
    test_outputs = evaluate_outputs(data["y_test_raw"], data["y_test_active"], test_prob, test_positive, threshold)
    add_active_threshold_output(val_outputs, data["y_val_raw"], data["y_val_active"], val_prob, val_positive, active_threshold)
    add_active_threshold_output(test_outputs, data["y_test_raw"], data["y_test_active"], test_prob, test_positive, active_threshold)
    result = {
        "model": "personalized_two_stage_fedprox_classifier_local_regressors",
        "feature_count": len(data["features"]),
        "clients": int(data["train_df"]["client_id"].nunique()),
        "active_train_rows": int(data["y_train_active"].sum()),
        "active_test_rows": int(data["y_test_active"].sum()),
        "classifier_history": classifier_history,
        "communication_mb": classifier_comm + regressor_comm,
        "selected_threshold": threshold,
        "val_thresholded_mae": val_mae,
        "active_threshold": active_threshold,
        "val_active_thresholded_active_mae": active_val_mae,
        "val": val_outputs,
        "test": test_outputs,
    }

    args.output.parent.mkdir(exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    write_plots(result)
    print(json.dumps(result["test"], indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=PROCESSED_DIR / "supervised_top100_context_hourly.csv")
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR / "personalized_two_stage_seed42.json")
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--local-epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--feature-set", choices=["base", "calendar", "context", "all"], default="base")
    parser.add_argument("--client-stats", action="store_true")
    parser.add_argument("--proximal-mu", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
