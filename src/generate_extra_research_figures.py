"""Generate additional dissertation figures for model interpretation."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

from device import get_training_device
from train_centralized import (
    MLP,
    TARGET,
    add_client_stats_many,
    chronological_split,
    metrics,
    predict,
)


ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = ROOT / "processed" / "supervised_top100_context_hourly.csv"
FIGURE_DIR = ROOT / "Research_Results" / "figures"
TABLE_DIR = ROOT / "Research_Results" / "tables"

CHECKPOINTS = {
    "Centralized base": ROOT / "models" / "research_centralized_base_seed42.pt",
    "FedProx base": ROOT / "models" / "research_fedprox_base_seed42.pt",
    "FedProx calendar": ROOT / "models" / "research_fedprox_calendar_seed42.pt",
}

OBSOLETE_FIGURES = [
    "centralized_base_peak_confusion_matrix_seed42.png",
    "fedprox_base_peak_confusion_matrix_seed42.png",
    "fedprox_calendar_peak_confusion_matrix_seed42.png",
    "fedprox_actual_vs_predicted_seed42.png",
    "fedprox_residual_distribution_seed42.png",
    "per_client_mae_boxplot_seed42.png",
    "per_client_mae_distribution_seed42.png",
]


def prepare_test_data(checkpoint: dict) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    data = pd.read_csv(INPUT_PATH, parse_dates=["time_bucket"], dtype={"client_id": str, "site_name": str}, low_memory=False)
    train_df, val_df, test_df, _, _ = chronological_split(data)
    features = list(checkpoint["features"])
    if any(feature.startswith("client_train_") for feature in features):
        non_client_features = [feature for feature in features if not feature.startswith("client_train_")]
        train_df, (_, test_df), _ = add_client_stats_many(train_df, [val_df, test_df], non_client_features)
    x_test = test_df[features].to_numpy(np.float32)
    mean = np.asarray(checkpoint["feature_mean"], dtype=np.float32)
    std = np.asarray(checkpoint["feature_std"], dtype=np.float32)
    x_test = ((x_test - mean) / std).astype(np.float32)
    y_test = np.clip(test_df[TARGET].to_numpy(np.float32), 0, None)
    return test_df, x_test, y_test


def predict_checkpoint(path: Path) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    device = get_training_device()
    checkpoint = torch.load(path, map_location=device)
    test_df, x_test, y_test = prepare_test_data(checkpoint)
    model = MLP(len(checkpoint["features"])).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    pred = predict(model, x_test, device, 4096, checkpoint["target_transform"])
    return test_df, y_test, pred


def load_predictions() -> tuple[pd.DataFrame, np.ndarray, dict[str, np.ndarray]]:
    predictions = {}
    test_df = None
    y_test = None
    for label, path in CHECKPOINTS.items():
        current_test_df, current_y, pred = predict_checkpoint(path)
        predictions[label] = pred
        test_df = current_test_df
        y_test = current_y
    assert test_df is not None and y_test is not None
    return test_df, y_test, predictions


def plot_per_client_clear() -> None:
    per_client = pd.read_csv(TABLE_DIR / "per_client_test_metrics_seed42.csv")

    pivot = per_client.pivot(index="client_id", columns="run", values="mae")
    ordered = pivot.sort_values("Centralized base").index
    plot_frame = pivot.loc[ordered].reset_index(drop=True)

    plt.figure(figsize=(10, 5))
    for column in plot_frame.columns:
        plt.plot(plot_frame.index + 1, plot_frame[column], linewidth=1.6, label=column)
    plt.xlabel("Client rank by centralized MAE")
    plt.ylabel("Per-client MAE (kWh)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "per_client_mae_ranked_lines_seed42.png", dpi=180)
    plt.close()

    fed = per_client[per_client["run"] == "FedProx base"].sort_values("mae", ascending=False).head(15).copy()
    fed["label"] = fed.apply(
        lambda row: f"{row['client_id']} - {str(row['site_name'])[:42]}",
        axis=1,
    )
    plt.figure(figsize=(10, 5.5))
    plt.barh(fed["label"], fed["mae"], color="#F58518")
    plt.gca().invert_yaxis()
    plt.xlabel("FedProx per-client MAE (kWh)")
    plt.ylabel("Client ID")
    plt.title("Highest-error clients for the selected FedProx model")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "per_client_top15_mae_seed42.png", dpi=180)
    plt.close()


def plot_correlation_heatmap() -> None:
    columns = [
        "target_energy_kwh",
        "energy_kwh",
        "session_count",
        "duration_seconds",
        "lag_1h",
        "lag_24h",
        "lag_168h",
        "rolling_24h_mean",
        "rolling_168h_mean",
        "is_weekend",
        "is_scotland_bank_holiday",
        "is_christmas_period",
        "is_summer_holiday_period",
        "connector_type_count",
        "connector_id_count",
    ]
    data = pd.read_csv(INPUT_PATH, usecols=lambda col: col in columns, low_memory=False)
    corr = data.corr(numeric_only=True)

    plt.figure(figsize=(10, 8))
    image = plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    plt.colorbar(image, fraction=0.046, pad=0.04)
    plt.xticks(range(len(corr.columns)), corr.columns, rotation=45, ha="right")
    plt.yticks(range(len(corr.index)), corr.index)
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "feature_correlation_heatmap.png", dpi=180)
    plt.close()


def plot_prediction_diagnostics(test_df: pd.DataFrame, y_test: np.ndarray, predictions: dict[str, np.ndarray]) -> None:
    rng = np.random.default_rng(42)
    sample_size = min(30_000, len(y_test))
    sample_idx = rng.choice(len(y_test), size=sample_size, replace=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True, sharey=True)
    for axis, label in zip(axes, ["Centralized base", "FedProx base"]):
        pred = predictions[label]
        axis.scatter(np.log1p(y_test[sample_idx]), np.log1p(pred[sample_idx]), s=5, alpha=0.22, color="#4C78A8")
        max_value = float(np.percentile(np.log1p(np.concatenate([y_test, pred])), 99.5))
        axis.plot([0, max_value], [0, max_value], color="black", linewidth=1)
        axis.set_title(label)
        axis.set_xlabel("Actual demand, log1p(kWh)")
        axis.set_xlim(0, max_value)
        axis.set_ylim(0, max_value)
    axes[0].set_ylabel("Predicted demand, log1p(kWh)")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "actual_vs_predicted_log_seed42.png", dpi=180)
    plt.close()

    plt.figure(figsize=(9, 5))
    bins = np.linspace(0, 20, 80)
    plt.hist(y_test, bins=bins, alpha=0.45, label="Actual", color="#4C78A8", density=True)
    for label, color in [("Centralized base", "#72B7B2"), ("FedProx base", "#F58518")]:
        plt.hist(predictions[label], bins=bins, alpha=0.45, label=label, color=color, density=True)
    plt.xlabel("Next-hour demand (kWh)")
    plt.ylabel("Density")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "actual_vs_predicted_distribution_seed42.png", dpi=180)
    plt.close()

    frame = pd.DataFrame({"actual": y_test})
    for label, values in predictions.items():
        frame[label] = np.abs(values - y_test)
    frame["demand_bin"] = pd.cut(
        frame["actual"],
        bins=[-0.01, 0.0, 5.0, 15.0, 30.0, np.inf],
        labels=["zero", "0-5", "5-15", "15-30", "30+"],
    )
    grouped = frame.groupby("demand_bin", observed=True)[list(predictions)].mean().reset_index()
    grouped.to_csv(TABLE_DIR / "mae_by_demand_bin_seed42.csv", index=False)

    x = np.arange(len(grouped))
    width = 0.25
    plt.figure(figsize=(9, 5))
    for offset, label in zip([-width, 0, width], predictions):
        plt.bar(x + offset, grouped[label], width=width, label=label)
    plt.xticks(x, grouped["demand_bin"])
    plt.xlabel("Actual demand bin (kWh)")
    plt.ylabel("Mean absolute error (kWh)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "mae_by_demand_bin_seed42.png", dpi=180)
    plt.close()

    prediction_frame = pd.DataFrame({"actual": y_test})
    for label, values in predictions.items():
        prediction_frame[label] = values
    calibration_rows = []
    bins = [-0.01, 0.0, 1.0, 5.0, 15.0, 30.0, np.inf]
    labels = ["zero", "0-1", "1-5", "5-15", "15-30", "30+"]
    prediction_frame["demand_bin"] = pd.cut(prediction_frame["actual"], bins=bins, labels=labels)
    for demand_bin, group in prediction_frame.groupby("demand_bin", observed=True):
        row = {
            "demand_bin": demand_bin,
            "mean_actual": group["actual"].mean(),
            "rows": len(group),
        }
        for label in predictions:
            row[f"mean_predicted_{label}"] = group[label].mean()
        calibration_rows.append(row)
    calibration = pd.DataFrame(calibration_rows)
    calibration.to_csv(TABLE_DIR / "mean_prediction_by_demand_bin_seed42.csv", index=False)

    x = np.arange(len(calibration))
    width = 0.2
    plt.figure(figsize=(10, 5))
    plt.bar(x - 1.5 * width, calibration["mean_actual"], width=width, label="Actual", color="#4C78A8")
    for offset, label, color in [
        (-0.5 * width, "Centralized base", "#72B7B2"),
        (0.5 * width, "FedProx base", "#F58518"),
        (1.5 * width, "FedProx calendar", "#54A24B"),
    ]:
        plt.bar(x + offset, calibration[f"mean_predicted_{label}"], width=width, label=label, color=color)
    plt.xticks(x, calibration["demand_bin"])
    plt.xlabel("Actual demand bin (kWh)")
    plt.ylabel("Mean next-hour demand (kWh)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "mean_prediction_by_demand_bin_seed42.png", dpi=180)
    plt.close()

    active = y_test > 1e-6
    active_rows = []
    for label, pred_values in predictions.items():
        active_error = pred_values[active] - y_test[active]
        active_rows.append(
            {
                "run": label,
                "active_rows": int(active.sum()),
                "active_mae": float(np.mean(np.abs(active_error))),
                "active_rmse": float(np.sqrt(np.mean(active_error**2))),
                "active_mean_actual": float(np.mean(y_test[active])),
                "active_mean_predicted": float(np.mean(pred_values[active])),
                "zero_rows": int((~active).sum()),
                "zero_mean_predicted": float(np.mean(pred_values[~active])),
            }
        )
    active_metrics = pd.DataFrame(active_rows)
    active_metrics.to_csv(TABLE_DIR / "active_demand_metrics_seed42.csv", index=False)

    x = np.arange(len(active_metrics))
    width = 0.35
    plt.figure(figsize=(8, 5))
    plt.bar(x - width / 2, active_metrics["active_mean_actual"], width=width, label="Actual active-hour mean", color="#4C78A8")
    plt.bar(x + width / 2, active_metrics["active_mean_predicted"], width=width, label="Predicted active-hour mean", color="#F58518")
    plt.xticks(x, active_metrics["run"], rotation=15, ha="right")
    plt.ylabel("Mean demand during active hours (kWh)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "active_hour_mean_prediction_seed42.png", dpi=180)
    plt.close()


def plot_peak_confusion_matrices(y_test: np.ndarray, predictions: dict[str, np.ndarray]) -> None:
    threshold = float(np.quantile(y_test[y_test > 0], 0.9))
    rows = []
    for label, pred in predictions.items():
        true_peak = y_test >= threshold
        pred_peak = pred >= threshold
        cm = confusion_matrix(true_peak, pred_peak, labels=[False, True])
        tn, fp, fn, tp = cm.ravel()
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        rows.append(
            {
                "run": label,
                "peak_threshold_kwh": threshold,
                "tn": tn,
                "fp": fp,
                "fn": fn,
                "tp": tp,
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }
        )
        display = ConfusionMatrixDisplay(cm, display_labels=["Normal", "Peak"])
        display.plot(cmap="Blues", values_format="d", colorbar=False)
        plt.title(f"{label}: peak confusion matrix")
        plt.tight_layout()
        filename = label.lower().replace(" ", "_") + "_peak_confusion_matrix_seed42.png"
        plt.savefig(FIGURE_DIR / filename, dpi=180)
        plt.close()
    pd.DataFrame(rows).to_csv(TABLE_DIR / "peak_confusion_metrics_from_regression_seed42.csv", index=False)


def plot_peak_threshold_diagnostic(y_test: np.ndarray, predictions: dict[str, np.ndarray]) -> None:
    threshold = float(np.quantile(y_test[y_test > 0], 0.9))
    rows = []
    for label, pred in predictions.items():
        rows.append({"run": label, "series": "actual", "value": float(np.percentile(y_test, 99))})
        rows.append({"run": label, "series": "predicted", "value": float(np.percentile(pred, 99))})

    frame = pd.DataFrame(rows)
    x = np.arange(len(predictions))
    width = 0.35
    actual = frame[frame["series"] == "actual"]["value"].to_numpy()
    predicted = frame[frame["series"] == "predicted"]["value"].to_numpy()

    plt.figure(figsize=(8, 5))
    plt.bar(x - width / 2, actual, width=width, label="Actual 99th percentile", color="#4C78A8")
    plt.bar(x + width / 2, predicted, width=width, label="Predicted 99th percentile", color="#F58518")
    plt.axhline(threshold, color="black", linestyle="--", linewidth=1.2, label=f"Peak threshold ({threshold:.1f} kWh)")
    plt.xticks(x, list(predictions), rotation=15, ha="right")
    plt.ylabel("Demand (kWh)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "peak_threshold_underprediction_seed42.png", dpi=180)
    plt.close()

    pd.DataFrame(
        [
            {
                "run": label,
                "actual_99th_percentile": float(np.percentile(y_test, 99)),
                "predicted_99th_percentile": float(np.percentile(pred, 99)),
                "actual_max": float(np.max(y_test)),
                "predicted_max": float(np.max(pred)),
                "peak_threshold_kwh": threshold,
            }
            for label, pred in predictions.items()
        ]
    ).to_csv(TABLE_DIR / "peak_threshold_underprediction_seed42.csv", index=False)


def remove_obsolete_figures() -> None:
    for filename in OBSOLETE_FIGURES:
        path = FIGURE_DIR / filename
        if path.exists():
            path.unlink()


def main() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    remove_obsolete_figures()
    test_df, y_test, predictions = load_predictions()
    plot_per_client_clear()
    plot_correlation_heatmap()
    plot_prediction_diagnostics(test_df, y_test, predictions)
    plot_peak_threshold_diagnostic(y_test, predictions)
    print(f"Wrote extra research figures to {FIGURE_DIR}")


if __name__ == "__main__":
    main()
