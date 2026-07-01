"""Generate dissertation-ready research result tables and plots."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from train_centralized import (
    MLP,
    TARGET,
    add_client_stats_many,
    chronological_split,
    metrics,
    predict,
)
from device import get_training_device


ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = ROOT / "processed" / "supervised_top100_context_hourly.csv"
OUTPUT_DIR = ROOT / "Research_Results"
TABLE_DIR = OUTPUT_DIR / "tables"
FIGURE_DIR = OUTPUT_DIR / "figures"


RUNS = {
    "Centralized base": "outputs/research_centralized_base_seed*.json",
    "Centralized calendar": "outputs/research_centralized_calendar_seed*.json",
    "FedProx base": "outputs/research_fedprox_base_seed*.json",
    "FedProx calendar": "outputs/research_fedprox_calendar_seed*.json",
}

SINGLE_RUNS = {
    "Centralized full context": ROOT / "outputs" / "centralized_top100_context_log1p_smoothl1_clientstats_seed42.json",
    "FedProx full context": ROOT / "outputs" / "fedprox_top100_context_log1p_smoothl1_clientstats_mu0001_seed42.json",
}

MODEL_CHECKPOINTS = {
    "Centralized base": ROOT / "models" / "research_centralized_base_seed42.pt",
    "FedProx base": ROOT / "models" / "research_fedprox_base_seed42.pt",
    "FedProx calendar": ROOT / "models" / "research_fedprox_calendar_seed42.pt",
}


def ensure_dirs() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def collect_runs() -> pd.DataFrame:
    rows = []
    for label, pattern in RUNS.items():
        for path in sorted(ROOT.glob(pattern)):
            data = load_json(path)
            rows.append(
                {
                    "run": label,
                    "seed": data.get("seed"),
                    "mae": data.get("mae"),
                    "rmse": data.get("rmse"),
                    "mape_nonzero": data.get("mape_nonzero"),
                    "feature_count": data.get("feature_count"),
                    "feature_set": data.get("feature_set"),
                    "best_epoch": data.get("best_epoch"),
                    "best_round": data.get("best_round"),
                    "selected_communication_mb": data.get("selected_communication_mb"),
                    "total_communication_mb": data.get("communication_mb"),
                }
            )
    return pd.DataFrame(rows)


def collect_ablation(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    seed42 = runs[runs["seed"] == 42].copy()
    rows.append(seed42[seed42["run"] == "Centralized base"].iloc[0].to_dict())
    rows.append(seed42[seed42["run"] == "Centralized calendar"].iloc[0].to_dict())
    rows.append(seed42[seed42["run"] == "FedProx base"].iloc[0].to_dict())
    rows.append(seed42[seed42["run"] == "FedProx calendar"].iloc[0].to_dict())
    for label, path in SINGLE_RUNS.items():
        data = load_json(path)
        rows.append(
            {
                "run": label,
                "seed": data.get("seed"),
                "mae": data.get("mae"),
                "rmse": data.get("rmse"),
                "mape_nonzero": data.get("mape_nonzero"),
                "feature_count": data.get("feature_count"),
                "feature_set": data.get("feature_set", "all"),
                "best_epoch": data.get("best_epoch"),
                "best_round": data.get("best_round"),
                "selected_communication_mb": data.get("selected_communication_mb"),
                "total_communication_mb": data.get("communication_mb"),
            }
        )
    return pd.DataFrame(rows)


def summarise_runs(runs: pd.DataFrame) -> pd.DataFrame:
    return (
        runs.groupby("run", as_index=False)
        .agg(
            seeds=("seed", "count"),
            mae_mean=("mae", "mean"),
            mae_std=("mae", "std"),
            rmse_mean=("rmse", "mean"),
            rmse_std=("rmse", "std"),
            mape_mean=("mape_nonzero", "mean"),
            mape_std=("mape_nonzero", "std"),
            feature_count=("feature_count", "first"),
            selected_comm_mb_mean=("selected_communication_mb", "mean"),
            selected_comm_mb_std=("selected_communication_mb", "std"),
        )
        .sort_values("mae_mean")
    )


def load_naive() -> pd.DataFrame:
    data = load_json(ROOT / "outputs" / "research_naive_top100_context.json")
    return pd.DataFrame(
        [
            {"run": name, **values}
            for name, values in data["baselines"].items()
        ]
    ).sort_values("mae")


def plot_metric_summary(summary: pd.DataFrame) -> None:
    order = summary.sort_values("mae_mean")["run"].tolist()
    for metric, err, ylabel, filename in [
        ("mae_mean", "mae_std", "MAE (kWh)", "multi_seed_mae.png"),
        ("rmse_mean", "rmse_std", "RMSE (kWh)", "multi_seed_rmse.png"),
        ("mape_mean", "mape_std", "MAPE on non-zero demand (%)", "multi_seed_mape.png"),
    ]:
        frame = summary.set_index("run").loc[order].reset_index()
        plt.figure(figsize=(9, 4.8))
        plt.bar(frame["run"], frame[metric], yerr=frame[err], capsize=5, color=["#4C78A8", "#72B7B2", "#F58518", "#54A24B"])
        plt.ylabel(ylabel)
        plt.xticks(rotation=20, ha="right")
        plt.tight_layout()
        plt.savefig(FIGURE_DIR / filename, dpi=180)
        plt.close()


def plot_ablation(ablation: pd.DataFrame) -> None:
    frame = ablation.copy()
    plt.figure(figsize=(10, 5))
    plt.bar(frame["run"], frame["mae"], color="#4C78A8")
    plt.ylabel("MAE (kWh)")
    plt.xticks(rotation=22, ha="right")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "feature_ablation_mae_seed42.png", dpi=180)
    plt.close()

    fed = frame[frame["run"].str.contains("FedProx")].copy()
    plt.figure(figsize=(7, 4.5))
    plt.scatter(fed["selected_communication_mb"], fed["mae"], s=90, color="#F58518")
    for _, row in fed.iterrows():
        plt.annotate(row["run"].replace("FedProx ", ""), (row["selected_communication_mb"], row["mae"]), xytext=(6, 5), textcoords="offset points")
    plt.xlabel("Selected communication cost (MB)")
    plt.ylabel("MAE (kWh)")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "communication_vs_mae_seed42.png", dpi=180)
    plt.close()


def plot_convergence() -> None:
    plt.figure(figsize=(8, 4.8))
    for label, path in [
        ("FedProx base", ROOT / "outputs" / "research_fedprox_base_seed42.json"),
        ("FedProx calendar", ROOT / "outputs" / "research_fedprox_calendar_seed42.json"),
    ]:
        data = load_json(path)
        history = pd.DataFrame(data["history"])
        plt.plot(history["round"], history["val_mae"], marker="o", label=label)
    plt.xlabel("Federated round")
    plt.ylabel("Validation MAE (kWh)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "fedprox_convergence_seed42.png", dpi=180)
    plt.close()


def plot_heterogeneity() -> None:
    heterogeneity = pd.read_csv(ROOT / "outputs" / "research_client_heterogeneity_top100.csv")
    heterogeneity.to_csv(TABLE_DIR / "client_heterogeneity_top100.csv", index=False)

    plt.figure(figsize=(8, 4.8))
    plt.hist(heterogeneity["mean_energy_kwh"], bins=20, color="#4C78A8", edgecolor="white")
    plt.xlabel("Mean hourly energy per client (kWh)")
    plt.ylabel("Number of clients")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "client_mean_energy_distribution.png", dpi=180)
    plt.close()

    plt.figure(figsize=(7, 5))
    plt.scatter(heterogeneity["zero_demand_share"], heterogeneity["mean_energy_kwh"], alpha=0.8, color="#F58518")
    plt.xlabel("Zero-demand share")
    plt.ylabel("Mean hourly energy (kWh)")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "client_zero_share_vs_mean_energy.png", dpi=180)
    plt.close()


def prepare_test_data(checkpoint: dict) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    data = pd.read_csv(INPUT_PATH, parse_dates=["time_bucket"], dtype={"client_id": str, "site_name": str}, low_memory=False)
    train_df, val_df, test_df, _, _ = chronological_split(data)
    features = list(checkpoint["features"])
    if any(feature.startswith("client_train_") for feature in features):
        train_df, (_, test_df), _ = add_client_stats_many(train_df, [val_df, test_df], [f for f in features if not f.startswith("client_train_")])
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


def paired_bootstrap(delta: np.ndarray, rng: np.random.Generator, samples: int = 500) -> tuple[float, float, float]:
    estimates = []
    n = len(delta)
    for _ in range(samples):
        idx = rng.integers(0, n, n)
        estimates.append(float(delta[idx].mean()))
    low, high = np.percentile(estimates, [2.5, 97.5])
    return float(delta.mean()), float(low), float(high)


def prediction_analysis() -> None:
    predictions = {}
    test_df = None
    y_test = None
    for label, path in MODEL_CHECKPOINTS.items():
        current_test_df, current_y, pred = predict_checkpoint(path)
        predictions[label] = pred
        test_df = current_test_df
        y_test = current_y

    assert test_df is not None and y_test is not None

    per_client_rows = []
    for label, pred in predictions.items():
        frame = test_df[["client_id", "site_name"]].copy()
        frame["true"] = y_test
        frame["pred"] = pred
        for client_id, group in frame.groupby("client_id"):
            row_metrics = metrics(group["pred"].to_numpy(), group["true"].to_numpy())
            per_client_rows.append(
                {
                    "run": label,
                    "client_id": client_id,
                    "site_name": group["site_name"].iloc[0],
                    "rows": len(group),
                    **row_metrics,
                }
            )
    per_client = pd.DataFrame(per_client_rows)
    per_client.to_csv(TABLE_DIR / "per_client_test_metrics_seed42.csv", index=False)

    plt.figure(figsize=(8, 5))
    for label in MODEL_CHECKPOINTS:
        values = per_client[per_client["run"] == label]["mae"]
        plt.hist(values, bins=18, alpha=0.55, label=label)
    plt.xlabel("Per-client MAE (kWh)")
    plt.ylabel("Number of clients")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "per_client_mae_distribution_seed42.png", dpi=180)
    plt.close()

    rng = np.random.default_rng(42)
    rows = []
    abs_errors = {label: np.abs(pred - y_test) for label, pred in predictions.items()}
    comparisons = [
        ("FedProx base - Centralized base", "FedProx base", "Centralized base"),
        ("FedProx calendar - FedProx base", "FedProx calendar", "FedProx base"),
        ("FedProx calendar - Centralized base", "FedProx calendar", "Centralized base"),
    ]
    for name, left, right in comparisons:
        delta = abs_errors[left] - abs_errors[right]
        mean_delta, ci_low, ci_high = paired_bootstrap(delta, rng)
        rows.append(
            {
                "comparison": name,
                "mean_mae_difference": mean_delta,
                "ci95_low": ci_low,
                "ci95_high": ci_high,
                "interpretation": "left better" if mean_delta < 0 else "right better",
            }
        )
    pd.DataFrame(rows).to_csv(TABLE_DIR / "paired_bootstrap_mae_differences_seed42.csv", index=False)


def write_markdown(summary: pd.DataFrame, ablation: pd.DataFrame, naive: pd.DataFrame) -> None:
    def markdown_table(frame: pd.DataFrame) -> str:
        frame = frame.copy()
        for column in frame.select_dtypes(include=[np.number]).columns:
            frame[column] = frame[column].map(lambda value: f"{value:.4f}" if pd.notna(value) else "")
        headers = list(frame.columns)
        lines = [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join("---" for _ in headers) + " |",
        ]
        for _, row in frame.iterrows():
            lines.append("| " + " | ".join(str(row[column]) for column in headers) + " |")
        return "\n".join(lines)

    lines = [
        "# Research Results Package",
        "",
        "## Multi-seed model summary",
        "",
        markdown_table(summary.round(4)),
        "",
        "## Seed-42 feature ablation",
        "",
        markdown_table(ablation[["run", "mae", "rmse", "mape_nonzero", "feature_count", "selected_communication_mb"]].round(4)),
        "",
        "## Naive baselines",
        "",
        markdown_table(naive.round(4)),
        "",
        "## Main interpretation",
        "",
        "- The learned models clearly outperform naive lag/rolling baselines on MAE.",
        "- The federated model remains close to the centralized model while keeping raw client data local.",
        "- Calendar features provide a small improvement for the seed-42 federated MAE/MAPE result, but the multi-seed results show that this improvement is not fully stable.",
        "- Full static context features are not recommended for the final model because they increased feature count and communication cost while hurting federated MAE.",
        "- Client heterogeneity is substantial: the top-100 clients still have high zero-demand shares and very different mean hourly demand.",
    ]
    (OUTPUT_DIR / "RESEARCH_RESULTS_SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ensure_dirs()
    runs = collect_runs()
    summary = summarise_runs(runs)
    ablation = collect_ablation(runs)
    naive = load_naive()

    runs.to_csv(TABLE_DIR / "multi_seed_runs.csv", index=False)
    summary.to_csv(TABLE_DIR / "multi_seed_summary.csv", index=False)
    ablation.to_csv(TABLE_DIR / "feature_ablation_seed42.csv", index=False)
    naive.to_csv(TABLE_DIR / "naive_baselines.csv", index=False)

    plot_metric_summary(summary)
    plot_ablation(ablation)
    plot_convergence()
    plot_heterogeneity()
    prediction_analysis()
    write_markdown(summary, ablation, naive)

    print(f"Wrote research results to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
