"""Generate final dissertation-ready figures and result table images."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = ROOT / "Research_Results"
TABLE_DIR = RESULT_DIR / "tables"
FINAL_FIGURE_DIR = RESULT_DIR / "final_figures"


METHOD_LABELS = {
    "Single-stage centralized": "Centralized\nsingle-stage",
    "Single-stage FedProx": "FedProx\nsingle-stage",
    "Two-stage centralized": "Centralized\ntwo-stage",
    "Two-stage FedProx": "FedProx\ntwo-stage",
    "Personalized two-stage expected_value": "Personalized\nexpected",
    "Personalized two-stage thresholded": "Personalized\nthresholded",
    "Personalized two-stage active_thresholded": "Personalized\nactive-tuned",
    "Boosted classifier + personalized regressor expected_value": "Boosted + local\nexpected",
    "Boosted classifier + personalized regressor thresholded": "Boosted + local\nthresholded",
    "Boosted classifier + personalized regressor active_thresholded": "Boosted + local\nactive-tuned",
}

COLORS = {
    "Centralized\nsingle-stage": "#4C78A8",
    "FedProx\nsingle-stage": "#F58518",
    "Centralized\ntwo-stage": "#72B7B2",
    "FedProx\ntwo-stage": "#E45756",
    "Personalized\nexpected": "#54A24B",
    "Personalized\nthresholded": "#B279A2",
    "Personalized\nactive-tuned": "#FF9DA6",
    "Boosted + local\nexpected": "#9D755D",
    "Boosted + local\nthresholded": "#59A14F",
    "Boosted + local\nactive-tuned": "#EDC948",
}


def ensure_dir() -> None:
    FINAL_FIGURE_DIR.mkdir(parents=True, exist_ok=True)


def load_comparison() -> pd.DataFrame:
    path = TABLE_DIR / "all_methodology_comparison_with_boosted_seed42.csv"
    if not path.exists():
        path = TABLE_DIR / "single_stage_vs_two_stage_seed42.csv"
    frame = pd.read_csv(path)
    frame["label"] = frame["run"].map(METHOD_LABELS).fillna(frame["run"])
    return frame


def save_bar(
    frame: pd.DataFrame,
    metric: str,
    ylabel: str,
    title: str,
    filename: str,
    methods: list[str],
    ylim: tuple[float, float] | None = None,
) -> None:
    plot = frame[frame["run"].isin(methods)].copy()
    plot["label"] = pd.Categorical(plot["label"], [METHOD_LABELS[m] for m in methods], ordered=True)
    plot = plot.sort_values("label")
    plt.figure(figsize=(10, 5.2))
    bars = plt.bar(plot["label"], plot[metric], color=[COLORS[label] for label in plot["label"]])
    for bar, value in zip(bars, plot[metric]):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{value:.2f}", ha="center", va="bottom", fontsize=9)
    plt.ylabel(ylabel)
    plt.title(title)
    if ylim:
        plt.ylim(*ylim)
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(FINAL_FIGURE_DIR / filename, dpi=220)
    plt.close()


def plot_main_performance(frame: pd.DataFrame) -> None:
    methods = [
        "Single-stage FedProx",
        "Two-stage FedProx",
        "Personalized two-stage thresholded",
        "Boosted classifier + personalized regressor thresholded",
    ]
    save_bar(frame, "mae", "Overall MAE (kWh)", "Best Overall Forecasting Performance", "01_overall_mae.png", methods, (0, 5))
    save_bar(frame, "rmse", "RMSE (kWh)", "Peak-Sensitive Error Comparison", "02_rmse.png", methods, (0, 13))
    save_bar(frame, "mape_nonzero", "MAPE on non-zero demand (%)", "Relative Error on Non-Zero Demand", "03_mape_nonzero.png", methods, (0, 150))


def plot_active_tradeoff(frame: pd.DataFrame) -> None:
    methods = [
        "Single-stage FedProx",
        "Personalized two-stage expected_value",
        "Boosted classifier + personalized regressor expected_value",
        "Boosted classifier + personalized regressor thresholded",
        "Boosted classifier + personalized regressor active_thresholded",
    ]
    save_bar(frame, "active_mae", "Active-hour MAE (kWh)", "Active Charging Event Accuracy", "04_active_hour_mae.png", methods, (0, 28))
    save_bar(
        frame,
        "active_mean_predicted",
        "Mean prediction during active hours (kWh)",
        "How Realistic Are Active-Hour Predictions?",
        "05_active_hour_mean_prediction.png",
        methods,
        (0, 26),
    )

    plot = frame[frame["run"].isin(methods)].copy()
    plot["label"] = pd.Categorical(plot["label"], [METHOD_LABELS[m] for m in methods], ordered=True)
    plot = plot.sort_values("label")
    x = np.arange(len(plot))
    width = 0.35
    plt.figure(figsize=(11, 5.4))
    plt.bar(x - width / 2, plot["active_mean_predicted"], width=width, label="Predicted", color="#F58518")
    plt.bar(x + width / 2, [24.55] * len(plot), width=width, label="Actual active mean", color="#4C78A8")
    plt.xticks(x, plot["label"])
    plt.ylabel("Mean demand during active hours (kWh)")
    plt.title("Predicted vs Actual Active-Hour Demand")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FINAL_FIGURE_DIR / "06_predicted_vs_actual_active_mean.png", dpi=220)
    plt.close()


def plot_classifier_quality(frame: pd.DataFrame) -> None:
    methods = [
        "Two-stage FedProx",
        "Personalized two-stage expected_value",
        "Boosted classifier + personalized regressor expected_value",
    ]
    plot = frame[frame["run"].isin(methods)].copy()
    plot["label"] = pd.Categorical(plot["label"], [METHOD_LABELS[m] for m in methods], ordered=True)
    plot = plot.sort_values("label")
    x = np.arange(len(plot))
    width = 0.35
    plt.figure(figsize=(8.5, 5))
    plt.bar(x - width / 2, plot["classifier_pr_auc"], width=width, label="PR-AUC", color="#4C78A8")
    plt.bar(x + width / 2, plot["classifier_f1"], width=width, label="F1", color="#F58518")
    for xpos, value in zip(x - width / 2, plot["classifier_pr_auc"]):
        plt.text(xpos, value, f"{value:.3f}", ha="center", va="bottom", fontsize=9)
    for xpos, value in zip(x + width / 2, plot["classifier_f1"]):
        plt.text(xpos, value, f"{value:.3f}", ha="center", va="bottom", fontsize=9)
    plt.xticks(x, plot["label"])
    plt.ylabel("Score")
    plt.ylim(0, 0.6)
    plt.title("Active-Event Classifier Quality")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FINAL_FIGURE_DIR / "07_classifier_quality.png", dpi=220)
    plt.close()


def plot_tradeoff_scatter(frame: pd.DataFrame) -> None:
    methods = [
        "Single-stage FedProx",
        "Personalized two-stage expected_value",
        "Personalized two-stage thresholded",
        "Personalized two-stage active_thresholded",
        "Boosted classifier + personalized regressor expected_value",
        "Boosted classifier + personalized regressor thresholded",
        "Boosted classifier + personalized regressor active_thresholded",
    ]
    plot = frame[frame["run"].isin(methods)].copy()
    plot["label"] = plot["run"].map(METHOD_LABELS)
    plot["legend_label"] = [f"{i}. {label.replace(chr(10), ' ')}" for i, label in enumerate(plot["label"], start=1)]
    plt.figure(figsize=(8.5, 6.2))
    for point_id, (_, row) in enumerate(plot.iterrows(), start=1):
        label = METHOD_LABELS[row["run"]]
        plt.scatter(row["mae"], row["active_mae"], s=120, color=COLORS[label], label=row["legend_label"])
        plt.text(row["mae"], row["active_mae"], str(point_id), ha="center", va="center", fontsize=9, color="white", weight="bold")
    plt.xlabel("Overall MAE (kWh)")
    plt.ylabel("Active-hour MAE (kWh)")
    plt.title("Trade-off Between Overall Error and Active-Event Accuracy")
    plt.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    plt.tight_layout()
    plt.savefig(FINAL_FIGURE_DIR / "08_overall_vs_active_tradeoff.png", dpi=220)
    plt.close()


def plot_heterogeneity() -> None:
    hetero_path = TABLE_DIR / "client_heterogeneity_top100.csv"
    if not hetero_path.exists():
        return
    hetero = pd.read_csv(hetero_path)
    plt.figure(figsize=(8, 5))
    plt.hist(hetero["mean_energy_kwh"], bins=20, color="#4C78A8", edgecolor="white")
    plt.xlabel("Mean hourly energy per client (kWh)")
    plt.ylabel("Number of clients")
    plt.title("Non-IID Demand Across Charge-Point Clients")
    plt.tight_layout()
    plt.savefig(FINAL_FIGURE_DIR / "09_client_mean_energy_distribution.png", dpi=220)
    plt.close()

    plt.figure(figsize=(7, 5))
    plt.scatter(hetero["zero_demand_share"], hetero["mean_energy_kwh"], alpha=0.8, color="#F58518")
    plt.xlabel("Zero-demand share")
    plt.ylabel("Mean hourly energy (kWh)")
    plt.title("Client Sparsity and Demand Heterogeneity")
    plt.tight_layout()
    plt.savefig(FINAL_FIGURE_DIR / "10_client_sparsity_vs_mean_energy.png", dpi=220)
    plt.close()


def create_result_table_image(frame: pd.DataFrame) -> None:
    methods = [
        "Single-stage FedProx",
        "Personalized two-stage thresholded",
        "Boosted classifier + personalized regressor thresholded",
        "Boosted classifier + personalized regressor expected_value",
        "Boosted classifier + personalized regressor active_thresholded",
    ]
    table = frame[frame["run"].isin(methods)].copy()
    table["Method"] = table["run"].map(
        {
            "Single-stage FedProx": "FedProx single-stage",
            "Personalized two-stage thresholded": "Personalized thresholded",
            "Boosted classifier + personalized regressor thresholded": "Boosted thresholded",
            "Boosted classifier + personalized regressor expected_value": "Boosted expected",
            "Boosted classifier + personalized regressor active_thresholded": "Boosted active-tuned",
        }
    )
    table = table[
        [
            "Method",
            "mae",
            "rmse",
            "active_mae",
            "active_mean_predicted",
            "classifier_pr_auc",
            "classifier_f1",
        ]
    ].rename(
        columns={
            "mae": "Overall MAE",
            "rmse": "RMSE",
            "active_mae": "Active MAE",
            "active_mean_predicted": "Active Mean Pred.",
            "classifier_pr_auc": "PR-AUC",
            "classifier_f1": "F1",
        }
    )
    for column in table.columns:
        if column != "Method":
            table[column] = table[column].map(lambda value: "" if pd.isna(value) else f"{value:.3f}")

    fig, ax = plt.subplots(figsize=(13, 3.2))
    ax.axis("off")
    mpl_table = ax.table(cellText=table.values, colLabels=table.columns, cellLoc="center", loc="center")
    mpl_table.auto_set_font_size(False)
    mpl_table.set_fontsize(9)
    mpl_table.scale(1, 1.6)
    for (row, col), cell in mpl_table.get_celld().items():
        if row == 0:
            cell.set_text_props(weight="bold", color="white")
            cell.set_facecolor("#4C78A8")
        elif row % 2 == 0:
            cell.set_facecolor("#F2F2F2")
        else:
            cell.set_facecolor("white")
    plt.title("Final Model Comparison", fontsize=14, weight="bold", pad=12)
    plt.tight_layout()
    plt.savefig(FINAL_FIGURE_DIR / "00_final_results_table.png", dpi=240)
    plt.close()
    table.to_csv(TABLE_DIR / "final_results_table_clean.csv", index=False)


def main() -> None:
    ensure_dir()
    frame = load_comparison()
    plot_main_performance(frame)
    plot_active_tradeoff(frame)
    plot_classifier_quality(frame)
    plot_tradeoff_scatter(frame)
    plot_heterogeneity()
    create_result_table_image(frame)
    print(f"Wrote final dissertation figures to {FINAL_FIGURE_DIR}")


if __name__ == "__main__":
    main()
