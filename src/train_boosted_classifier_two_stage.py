"""Two-stage pipeline with a boosted active-event classifier.

This is an upper-bound/targeted improvement experiment: use a stronger active
classifier, then combine it with personalized positive-demand regressors.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from train_personalized_two_stage import (
    evaluate_outputs,
    predict_personal_regressors,
    train_personal_regressors,
    tune_active_threshold,
    tune_threshold,
)
from train_two_stage import classifier_metrics, prepare_data, set_seed
from device import get_training_device


ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "processed"
OUTPUT_DIR = ROOT / "outputs"
TABLE_DIR = ROOT / "Research_Results" / "tables"
FIGURE_DIR = ROOT / "Research_Results" / "figures"


def train_boosted_classifier(x: np.ndarray, y: np.ndarray, max_iter: int, seed: int) -> HistGradientBoostingClassifier:
    positives = max(float(y.sum()), 1.0)
    negatives = max(float(len(y) - y.sum()), 1.0)
    positive_weight = negatives / positives
    sample_weight = np.where(y > 0, positive_weight, 1.0)
    model = HistGradientBoostingClassifier(
        max_iter=max_iter,
        learning_rate=0.06,
        max_leaf_nodes=31,
        l2_regularization=0.05,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=seed,
        verbose=0,
    )
    model.fit(x, y, sample_weight=sample_weight)
    return model


def summarize(result: dict) -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for output_name in ["expected_value", "thresholded", "active_thresholded"]:
        row = result["test"][output_name]
        rows.append(
            {
                "run": f"Boosted classifier + personalized regressor {output_name}",
                "mae": row["mae"],
                "rmse": row["rmse"],
                "mape_nonzero": row["mape_nonzero"],
                "active_mae": row["active_mae"],
                "active_mean_predicted": row["active_mean_predicted"],
                "zero_mean_predicted": row["zero_mean_predicted"],
                "classifier_pr_auc": row["classifier"]["pr_auc"],
                "classifier_f1": row["classifier"]["f1"],
                "threshold": row.get("threshold"),
                "communication_mb": 0.0,
            }
        )
    boosted = pd.DataFrame(rows)
    boosted.to_csv(TABLE_DIR / "boosted_classifier_two_stage_seed42.csv", index=False)

    base_path = TABLE_DIR / "single_stage_vs_two_stage_seed42.csv"
    if base_path.exists():
        base = pd.read_csv(base_path)
        combined = pd.concat([base, boosted], ignore_index=True, sort=False)
    else:
        combined = boosted
    combined.to_csv(TABLE_DIR / "all_methodology_comparison_with_boosted_seed42.csv", index=False)

    plot_frame = combined[
        combined["run"].isin(
            [
                "Single-stage FedProx",
                "Personalized two-stage expected_value",
                "Boosted classifier + personalized regressor expected_value",
                "Boosted classifier + personalized regressor thresholded",
                "Boosted classifier + personalized regressor active_thresholded",
            ]
        )
    ].copy()
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for axis, metric, title in [
        (axes[0], "mae", "Overall MAE"),
        (axes[1], "active_mae", "Active-hour MAE"),
        (axes[2], "active_mean_predicted", "Active-hour mean prediction"),
    ]:
        axis.bar(plot_frame["run"], plot_frame[metric], color=["#4C78A8", "#72B7B2", "#F58518", "#54A24B", "#B279A2"])
        axis.set_title(title)
        axis.tick_params(axis="x", rotation=25)
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "boosted_classifier_two_stage_comparison_seed42.png", dpi=180)
    plt.close()


def run(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = get_training_device()
    print(f"Using device for local regressors: {device}")
    data = prepare_data(args.input, args.feature_set, args.client_stats)

    print("Training boosted active-event classifier")
    classifier = train_boosted_classifier(data["x_train"], data["y_train_active"], args.max_iter, args.seed)
    val_prob = classifier.predict_proba(data["x_val"])[:, 1].astype(np.float32)
    test_prob = classifier.predict_proba(data["x_test"])[:, 1].astype(np.float32)
    print("Validation classifier:", classifier_metrics(val_prob, data["y_val_active"]))

    print("Training personalized local positive-demand regressors")
    regressors = train_personal_regressors(data, args.local_epochs, args.batch_size, device)
    val_positive = predict_personal_regressors(regressors, data["val_df"], data["x_val"], device, args.batch_size)
    test_positive = predict_personal_regressors(regressors, data["test_df"], data["x_test"], device, args.batch_size)

    threshold, val_mae = tune_threshold(val_prob, val_positive, data["y_val_raw"])
    active_threshold, active_val_mae = tune_active_threshold(val_prob, val_positive, data["y_val_raw"])
    val_outputs = evaluate_outputs(data["y_val_raw"], data["y_val_active"], val_prob, val_positive, threshold)
    test_outputs = evaluate_outputs(data["y_test_raw"], data["y_test_active"], test_prob, test_positive, threshold)

    for outputs, y_true, y_active, prob, positive in [
        (val_outputs, data["y_val_raw"], data["y_val_active"], val_prob, val_positive),
        (test_outputs, data["y_test_raw"], data["y_test_active"], test_prob, test_positive),
    ]:
        pred = np.where(prob >= active_threshold, positive, 0.0)
        from train_personalized_two_stage import add_active_threshold_output

        add_active_threshold_output(outputs, y_true, y_active, prob, positive, active_threshold)

    result = {
        "model": "boosted_classifier_personalized_positive_regressors",
        "feature_count": len(data["features"]),
        "classifier": "HistGradientBoostingClassifier",
        "max_iter": args.max_iter,
        "selected_threshold": threshold,
        "val_thresholded_mae": val_mae,
        "active_threshold": active_threshold,
        "val_active_thresholded_active_mae": active_val_mae,
        "val_classifier": classifier_metrics(val_prob, data["y_val_active"]),
        "test": test_outputs,
        "val": val_outputs,
    }

    args.output.parent.mkdir(exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    summarize(result)
    print(json.dumps(result["test"], indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=PROCESSED_DIR / "supervised_top100_context_hourly.csv")
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR / "boosted_classifier_two_stage_seed42.json")
    parser.add_argument("--feature-set", choices=["base", "calendar", "context", "all"], default="base")
    parser.add_argument("--client-stats", action="store_true")
    parser.add_argument("--max-iter", type=int, default=160)
    parser.add_argument("--local-epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
