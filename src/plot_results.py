"""Create dissertation-ready plots from experiment summaries."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs"


def label_row(row: pd.Series) -> str:
    model = str(row["model"])
    if model == "centralized_mlp":
        return f"Centralized {int(row['epochs'])} ep"
    if model == "fedavg_mlp":
        return f"FedAvg {int(row['clients'])} clients"
    return model.replace("_", " ").title()


def plot_results(input_path: Path, output_dir: Path) -> None:
    data = pd.read_csv(input_path)
    for column in ["clients", "epochs", "rounds", "mae", "rmse", "mape_nonzero", "communication_mb"]:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    latest = data[
        ((data["target_transform"] == "log1p") & (data["model"].isin(["centralized_mlp", "fedavg_mlp"])))
        | (data["model"].isin(["rolling_24h_mean", "rolling_168h_mean"]))
    ].copy()
    latest["label"] = latest.apply(label_row, axis=1)

    output_dir.mkdir(exist_ok=True)

    metric_order = ["mae", "rmse", "mape_nonzero"]
    metric_titles = {
        "mae": "MAE (kWh)",
        "rmse": "RMSE (kWh)",
        "mape_nonzero": "MAPE on nonzero demand (%)",
    }
    for metric in metric_order:
        plot_data = latest.dropna(subset=[metric]).sort_values(metric)
        plt.figure(figsize=(10, 5))
        plt.bar(plot_data["label"], plot_data[metric])
        plt.ylabel(metric_titles[metric])
        plt.xticks(rotation=35, ha="right")
        plt.tight_layout()
        out = output_dir / f"comparison_{metric}.png"
        plt.savefig(out, dpi=180)
        plt.close()
        print(f"Wrote {out}")

    fedavg = data[(data["model"] == "fedavg_mlp") & data["communication_mb"].notna()].copy()
    fedavg = fedavg.sort_values(["clients", "rounds", "target_transform"])
    plt.figure(figsize=(8, 5))
    plt.scatter(fedavg["communication_mb"], fedavg["mae"])
    for _, row in fedavg.iterrows():
        plt.annotate(
            f"{int(row['clients'])} clients, {int(row['rounds'])} rounds",
            (row["communication_mb"], row["mae"]),
            textcoords="offset points",
            xytext=(5, 5),
            fontsize=8,
        )
    plt.xlabel("Communication cost (MB)")
    plt.ylabel("MAE (kWh)")
    plt.tight_layout()
    out = output_dir / "fedavg_communication_vs_mae.png"
    plt.savefig(out, dpi=180)
    plt.close()
    print(f"Wrote {out}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=OUTPUT_DIR / "experiment_summary.csv")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR / "figures")
    args = parser.parse_args()
    plot_results(args.input, args.output_dir)


if __name__ == "__main__":
    main()

