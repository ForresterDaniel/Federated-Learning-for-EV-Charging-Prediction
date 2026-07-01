"""Package the best advanced TCN pipeline outputs."""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
ADVANCED = ROOT / "Advanced_Pipeline"
LIGHTWEIGHT = ROOT / "Lightweight_Pipeline"


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def rating(metric: str, value: float) -> str:
    if metric == "mae":
        if value < 4.1:
            return "Very Good"
        if value < 4.5:
            return "Good-to-Very Good"
        return "Good"
    if metric == "rmse":
        if value < 12:
            return "Mid"
        return "Poor-to-Mid"
    if metric == "mape_nonzero":
        if value < 110:
            return "Mid"
        if value < 160:
            return "Poor-to-Mid"
        return "Poor"
    return ""


def main() -> None:
    for directory in [ADVANCED / "metrics", ADVANCED / "figures", ADVANCED / "models"]:
        directory.mkdir(parents=True, exist_ok=True)

    tcn = load_json(ADVANCED / "metrics" / "tcn_top100_metrics.json")
    fedavg_tcn_path = ADVANCED / "metrics" / "fedavg_tcn_top50_metrics.json"
    fedavg_tcn = load_json(fedavg_tcn_path) if fedavg_tcn_path.exists() else None
    lightweight_central = load_json(LIGHTWEIGHT / "metrics" / "centralized_final_metrics.json")
    lightweight_fedavg = load_json(LIGHTWEIGHT / "metrics" / "fedavg_final_metrics.json")

    rows = [
        {
            "pipeline": "Advanced TCN",
            "model": "TCN Regressor",
            "metric": metric,
            "value": tcn[metric],
            "rating": rating(metric, tcn[metric]),
        }
        for metric in ["mae", "rmse", "mape_nonzero"]
    ]
    rows.extend(
        [
            {
                "pipeline": "Lightweight",
                "model": "Centralized MLP",
                "metric": metric,
                "value": lightweight_central[metric],
                "rating": rating(metric, lightweight_central[metric]),
            }
            for metric in ["mae", "rmse", "mape_nonzero"]
        ]
    )
    if fedavg_tcn:
        rows.extend(
            [
                {
                    "pipeline": "Advanced TCN",
                    "model": "FedAvg TCN",
                    "metric": metric,
                    "value": fedavg_tcn[metric],
                    "rating": rating(metric, fedavg_tcn[metric]),
                }
                for metric in ["mae", "rmse", "mape_nonzero"]
            ]
        )
    rows.extend(
        [
            {
                "pipeline": "Lightweight",
                "model": "FedAvg MLP",
                "metric": metric,
                "value": lightweight_fedavg[metric],
                "rating": rating(metric, lightweight_fedavg[metric]),
            }
            for metric in ["mae", "rmse", "mape_nonzero"]
        ]
    )

    with (ADVANCED / "metrics" / "advanced_comparison_metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["pipeline", "model", "metric", "value", "rating"])
        writer.writeheader()
        writer.writerows(rows)

    shutil.copy2(ADVANCED / "metrics" / "tcn_top100_metrics.json", ADVANCED / "metrics" / "tcn_final_metrics.json")
    shutil.copy2(ADVANCED / "models" / "tcn_top100.pt", ADVANCED / "models" / "tcn_final.pt")

    labels = ["MAE", "RMSE", "MAPE"]
    metrics = ["mae", "rmse", "mape_nonzero"]
    x = range(len(labels))
    width = 0.25
    plt.figure(figsize=(9, 5))
    plt.bar([i - width for i in x], [lightweight_central[m] for m in metrics], width, label="Lightweight Centralized")
    plt.bar(list(x), [lightweight_fedavg[m] for m in metrics], width, label="Lightweight FedAvg")
    plt.bar([i + width for i in x], [tcn[m] for m in metrics], width, label="Advanced TCN")
    plt.xticks(list(x), labels)
    plt.ylabel("Metric value")
    plt.title("Advanced TCN vs Lightweight Pipeline")
    plt.legend()
    plt.tight_layout()
    plt.savefig(ADVANCED / "figures" / "advanced_vs_lightweight_metrics.png", dpi=180)
    plt.close()

    history = tcn["history"]
    epochs = [row["epoch"] for row in history]
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, [row["val_mae"] for row in history], marker="o", label="Validation MAE")
    plt.plot(epochs, [row["val_rmse"] for row in history], marker="o", label="Validation RMSE")
    plt.xlabel("Epoch")
    plt.ylabel("kWh")
    plt.title("Advanced TCN Validation History")
    plt.legend()
    plt.tight_layout()
    plt.savefig(ADVANCED / "figures" / "tcn_final_validation_history.png", dpi=180)
    plt.close()

    markdown = f"""# Advanced Pipeline Results

## Architecture

Temporal Convolutional Network (TCN), trained on the laptop GPU with a 72-hour lookback window.

## Final TCN Metrics

| Metric | Value | Rating |
|---|---:|---|
| MAE | {tcn['mae']:.3f} kWh | {rating('mae', tcn['mae'])} |
| RMSE | {tcn['rmse']:.3f} kWh | {rating('rmse', tcn['rmse'])} |
| MAPE | {tcn['mape_nonzero']:.2f}% | {rating('mape_nonzero', tcn['mape_nonzero'])} |

## Comparison

| Model | MAE | RMSE | MAPE |
|---|---:|---:|---:|
| Lightweight Centralized MLP | {lightweight_central['mae']:.3f} | {lightweight_central['rmse']:.3f} | {lightweight_central['mape_nonzero']:.2f}% |
| Lightweight FedAvg MLP | {lightweight_fedavg['mae']:.3f} | {lightweight_fedavg['rmse']:.3f} | {lightweight_fedavg['mape_nonzero']:.2f}% |
| Advanced TCN | {tcn['mae']:.3f} | {tcn['rmse']:.3f} | {tcn['mape_nonzero']:.2f}% |
{f"| FedAvg TCN Top-50 | {fedavg_tcn['mae']:.3f} | {fedavg_tcn['rmse']:.3f} | {fedavg_tcn['mape_nonzero']:.2f}% |" if fedavg_tcn else ""}

## Takeaway

The centralized TCN achieved the best centralized MAE so far, but it did not beat the lightweight FedAvg model on MAPE. The exploratory FedAvg-TCN run worked on GPU, but performed worse and used more communication, so the lightweight MLP remains the better federated-learning deliverable.
"""
    (ADVANCED / "ADVANCED_RESULTS.md").write_text(markdown, encoding="utf-8")
    print(f"Packaged advanced pipeline in {ADVANCED}")


if __name__ == "__main__":
    main()
