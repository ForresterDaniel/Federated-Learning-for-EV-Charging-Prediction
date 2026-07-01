"""Package final dissertation pipeline metrics, figures, and model weights."""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
FINAL_DIR = ROOT / "Final_Pipeline"
METRICS_DIR = FINAL_DIR / "metrics"
FIGURES_DIR = FINAL_DIR / "figures"
MODELS_DIR = FINAL_DIR / "models"

CENTRALIZED = ROOT / "outputs" / "final" / "centralized_final_metrics.json"
FEDAVG = ROOT / "outputs" / "final" / "fedavg_final_metrics.json"
PEAK_CENTRALIZED = ROOT / "outputs" / "centralized_peak_top100_p90_focal_valthreshold_seed42.json"
PEAK_FEDAVG = ROOT / "outputs" / "fedavg_peak_top100_p90_focal_valthreshold_seed42.json"


def rating(metric: str, value: float) -> str:
    if metric == "mae":
        if value < 4.0:
            return "Very Good"
        if value < 4.5:
            return "Good-to-Very Good"
        if value < 6.0:
            return "Good"
        return "Mid"
    if metric == "rmse":
        if value < 9:
            return "Good"
        if value < 12:
            return "Mid"
        return "Poor-to-Mid"
    if metric == "mape_nonzero":
        if value < 100:
            return "Good"
        if value < 130:
            return "Mid"
        if value < 180:
            return "Poor-to-Mid"
        return "Poor"
    if metric in {"communication_mb", "selected_communication_mb"}:
        if value < 5:
            return "Very Good"
        if value < 30:
            return "Very Good"
        return "Good"
    if metric == "roc_auc":
        if value >= 0.85:
            return "Very Good"
        if value >= 0.80:
            return "Good"
        if value >= 0.70:
            return "Mid"
        return "Poor"
    if metric == "pr_auc":
        if value >= 0.30:
            return "Good"
        if value >= 0.20:
            return "Mid"
        if value >= 0.10:
            return "Poor-to-Mid"
        return "Poor"
    if metric in {"selected_precision", "selected_recall", "selected_f1"}:
        if value >= 0.70:
            return "Very Good"
        if value >= 0.50:
            return "Good"
        if value >= 0.25:
            return "Mid"
        return "Poor-to-Mid"
    return ""


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(rows: list[dict], path: Path) -> None:
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def regression_rows(centralized: dict, fedavg: dict) -> list[dict]:
    rows = []
    for label, data in [("Centralized MLP", centralized), ("FedAvg MLP", fedavg)]:
        for metric in ["mae", "rmse", "mape_nonzero"]:
            rows.append(
                {
                    "section": "Demand Forecasting",
                    "model": label,
                    "metric": metric,
                    "value": data[metric],
                    "rating": rating(metric, data[metric]),
                }
            )
        if label == "FedAvg MLP":
            rows.append(
                {
                    "section": "Demand Forecasting",
                    "model": label,
                    "metric": "selected_communication_mb",
                    "value": data["selected_communication_mb"],
                    "rating": rating("selected_communication_mb", data["selected_communication_mb"]),
                }
            )
            rows.append(
                {
                    "section": "Demand Forecasting",
                    "model": label,
                    "metric": "full_exploration_communication_mb",
                    "value": data["communication_mb"],
                    "rating": rating("communication_mb", data["communication_mb"]),
                }
            )
    return rows


def peak_rows(centralized: dict, fedavg: dict) -> list[dict]:
    rows = []
    for label, data in [("Centralized Peak MLP", centralized), ("FedAvg Peak MLP", fedavg)]:
        for metric in ["roc_auc", "pr_auc", "selected_precision", "selected_recall", "selected_f1"]:
            rows.append(
                {
                    "section": "Peak-Risk Classification",
                    "model": label,
                    "metric": metric,
                    "value": data[metric],
                    "rating": rating(metric, data[metric]),
                }
            )
        if label == "FedAvg Peak MLP":
            rows.append(
                {
                    "section": "Peak-Risk Classification",
                    "model": label,
                    "metric": "communication_mb",
                    "value": data["communication_mb"],
                    "rating": rating("communication_mb", data["communication_mb"]),
                }
            )
    return rows


def plot_regression_metrics(centralized: dict, fedavg: dict) -> None:
    labels = ["MAE", "RMSE", "MAPE"]
    metrics = ["mae", "rmse", "mape_nonzero"]
    central_values = [centralized[m] for m in metrics]
    fed_values = [fedavg[m] for m in metrics]
    x = range(len(labels))
    width = 0.35

    plt.figure(figsize=(9, 5))
    plt.bar([i - width / 2 for i in x], central_values, width, label="Centralized")
    plt.bar([i + width / 2 for i in x], fed_values, width, label="FedAvg")
    plt.xticks(list(x), labels)
    plt.ylabel("Metric value")
    plt.title("Final Demand Forecasting Metrics")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "final_regression_metrics.png", dpi=180)
    plt.close()


def plot_fedavg_convergence(fedavg: dict) -> None:
    history = fedavg["history"]
    rounds = [row["round"] for row in history]
    for metric in ["val_mae", "val_rmse", "val_mape_nonzero", "communication_mb"]:
        plt.figure(figsize=(8, 5))
        plt.plot(rounds, [row[metric] for row in history], marker="o")
        plt.xlabel("Federated round")
        plt.ylabel(metric.replace("_", " ").upper())
        plt.title(f"FedAvg Convergence: {metric}")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / f"fedavg_convergence_{metric}.png", dpi=180)
        plt.close()


def plot_centralized_history(centralized: dict) -> None:
    history = centralized["history"]
    epochs = [row["epoch"] for row in history]
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, [row["val_mae"] for row in history], marker="o", label="Validation MAE")
    plt.plot(epochs, [row["val_rmse"] for row in history], marker="o", label="Validation RMSE")
    plt.xlabel("Epoch")
    plt.ylabel("kWh")
    plt.title("Centralized Validation History")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "centralized_validation_history.png", dpi=180)
    plt.close()


def plot_peak_metrics(centralized: dict, fedavg: dict) -> None:
    labels = ["ROC-AUC", "PR-AUC", "Precision", "Recall", "F1"]
    metrics = ["roc_auc", "pr_auc", "selected_precision", "selected_recall", "selected_f1"]
    central_values = [centralized[m] for m in metrics]
    fed_values = [fedavg[m] for m in metrics]
    x = range(len(labels))
    width = 0.35

    plt.figure(figsize=(9, 5))
    plt.bar([i - width / 2 for i in x], central_values, width, label="Centralized")
    plt.bar([i + width / 2 for i in x], fed_values, width, label="FedAvg")
    plt.xticks(list(x), labels)
    plt.ylabel("Score")
    plt.title("Final Peak-Risk Classification Metrics")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "final_peak_metrics.png", dpi=180)
    plt.close()


def write_markdown(rows: list[dict], centralized: dict, fedavg: dict, peak_c: dict, peak_f: dict) -> None:
    retained = (centralized["mae"] / fedavg["mae"]) * 100
    delta = fedavg["mae"] - centralized["mae"]
    lines = [
        "# Final Pipeline Results",
        "",
        "## Headline",
        "",
        f"FedAvg achieved **{fedavg['mae']:.3f} kWh MAE** versus **{centralized['mae']:.3f} kWh MAE** for centralized learning across 100 charge-point clients.",
        f"The absolute MAE gap is **{delta:.3f} kWh**, meaning FedAvg retained approximately **{retained:.1f}%** of centralized MAE performance while keeping raw station data local.",
        "",
        "## Final Demand Forecasting Metrics",
        "",
        "| Model | Metric | Value | Rating |",
        "|---|---:|---:|---|",
    ]
    for row in rows:
        if row["section"] == "Demand Forecasting":
            lines.append(f"| {row['model']} | {row['metric']} | {float(row['value']):.3f} | {row['rating']} |")
    lines.extend(
        [
            "",
            "## Final Peak-Risk Metrics",
            "",
            "| Model | Metric | Value | Rating |",
            "|---|---:|---:|---|",
        ]
    )
    for row in rows:
        if row["section"] == "Peak-Risk Classification":
            lines.append(f"| {row['model']} | {row['metric']} | {float(row['value']):.3f} | {row['rating']} |")
    lines.extend(
        [
            "",
            "## Model Selection",
            "",
            f"- Centralized best epoch: `{centralized['best_epoch']}`.",
            f"- FedAvg best round: `{fedavg['best_round']}`.",
            f"- FedAvg selected communication cost: `{fedavg['selected_communication_mb']:.3f} MB`.",
            f"- FedAvg full 10-round exploration cost: `{fedavg['communication_mb']:.3f} MB`.",
            "",
            "## Saved Weights",
            "",
            "- `models/centralized_final.pt`",
            "- `models/fedavg_final.pt`",
            "",
            "## Figures",
            "",
            "- `figures/final_regression_metrics.png`",
            "- `figures/centralized_validation_history.png`",
            "- `figures/fedavg_convergence_val_mae.png`",
            "- `figures/fedavg_convergence_val_rmse.png`",
            "- `figures/fedavg_convergence_val_mape_nonzero.png`",
            "- `figures/fedavg_convergence_communication_mb.png`",
            "- `figures/final_peak_metrics.png`",
            "",
        ]
    )
    (FINAL_DIR / "FINAL_RESULTS.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    for directory in [METRICS_DIR, FIGURES_DIR, MODELS_DIR]:
        directory.mkdir(parents=True, exist_ok=True)

    centralized = load_json(CENTRALIZED)
    fedavg = load_json(FEDAVG)
    peak_c = load_json(PEAK_CENTRALIZED)
    peak_f = load_json(PEAK_FEDAVG)

    rows = regression_rows(centralized, fedavg) + peak_rows(peak_c, peak_f)
    write_csv(rows, METRICS_DIR / "final_metrics_with_ratings.csv")

    (METRICS_DIR / "centralized_final_metrics.json").write_text(json.dumps(centralized, indent=2), encoding="utf-8")
    (METRICS_DIR / "fedavg_final_metrics.json").write_text(json.dumps(fedavg, indent=2), encoding="utf-8")
    (METRICS_DIR / "centralized_peak_final_metrics.json").write_text(json.dumps(peak_c, indent=2), encoding="utf-8")
    (METRICS_DIR / "fedavg_peak_final_metrics.json").write_text(json.dumps(peak_f, indent=2), encoding="utf-8")

    shutil.copy2(ROOT / "models" / "final" / "centralized_final.pt", MODELS_DIR / "centralized_final.pt")
    shutil.copy2(ROOT / "models" / "final" / "fedavg_final.pt", MODELS_DIR / "fedavg_final.pt")

    plot_regression_metrics(centralized, fedavg)
    plot_fedavg_convergence(fedavg)
    plot_centralized_history(centralized)
    plot_peak_metrics(peak_c, peak_f)
    write_markdown(rows, centralized, fedavg, peak_c, peak_f)

    print(f"Packaged final pipeline in {FINAL_DIR}")


if __name__ == "__main__":
    main()

