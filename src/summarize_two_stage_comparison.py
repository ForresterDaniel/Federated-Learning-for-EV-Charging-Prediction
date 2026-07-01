"""Summarize single-stage versus two-stage results."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
TABLE_DIR = ROOT / "Research_Results" / "tables"
FIGURE_DIR = ROOT / "Research_Results" / "figures"


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    single_central = load_json(ROOT / "outputs" / "research_centralized_base_seed42.json")
    single_fedprox = load_json(ROOT / "outputs" / "research_fedprox_base_seed42.json")
    active_single = pd.read_csv(TABLE_DIR / "active_demand_metrics_seed42.csv")
    two_stage = load_json(ROOT / "outputs" / "two_stage_base_clientstats_seed42.json")

    rows = []
    for label, row in [
        ("Single-stage centralized", single_central),
        ("Single-stage FedProx", single_fedprox),
    ]:
        active_row = active_single[active_single["run"].str.contains("Centralized" if "centralized" in label else "FedProx base")].iloc[0]
        rows.append(
            {
                "run": label,
                "mae": row["mae"],
                "rmse": row["rmse"],
                "mape_nonzero": row["mape_nonzero"],
                "active_mae": active_row["active_mae"],
                "active_mean_predicted": active_row["active_mean_predicted"],
                "zero_mean_predicted": active_row["zero_mean_predicted"],
                "classifier_pr_auc": None,
                "classifier_f1": None,
                "communication_mb": row.get("selected_communication_mb", 0.0),
            }
        )

    for label, row in two_stage.items():
        rows.append(
            {
                "run": label,
                "mae": row["mae"],
                "rmse": row["rmse"],
                "mape_nonzero": row["mape_nonzero"],
                "active_mae": row["active_mae"],
                "active_mean_predicted": row["active_mean_predicted"],
                "zero_mean_predicted": row["zero_mean_predicted"],
                "classifier_pr_auc": row["classifier"]["pr_auc"],
                "classifier_f1": row["classifier"]["f1"],
                "communication_mb": row["communication_mb"],
            }
        )

    summary = pd.DataFrame(rows)
    personalized_path = TABLE_DIR / "personalized_two_stage_seed42.csv"
    if personalized_path.exists():
        personalized = pd.read_csv(personalized_path)
        summary = pd.concat([summary, personalized], ignore_index=True, sort=False)
    summary.to_csv(TABLE_DIR / "single_stage_vs_two_stage_seed42.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    plot_summary = summary[
        summary["run"].isin(
            [
                "Single-stage FedProx",
                "Two-stage FedProx",
                "Personalized two-stage expected_value",
                "Personalized two-stage thresholded",
                "Personalized two-stage active_thresholded",
            ]
        )
    ].copy()
    for axis, metric, title in [
        (axes[0], "mae", "Overall MAE"),
        (axes[1], "active_mae", "Active-hour MAE"),
        (axes[2], "active_mean_predicted", "Mean prediction on active hours"),
    ]:
        axis.bar(plot_summary["run"], plot_summary[metric], color=["#4C78A8", "#F58518", "#72B7B2", "#54A24B", "#B279A2"])
        axis.set_title(title)
        axis.tick_params(axis="x", rotation=25)
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "single_stage_vs_two_stage_seed42.png", dpi=180)
    plt.close()

    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
