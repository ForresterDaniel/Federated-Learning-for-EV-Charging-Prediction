"""Generate learning-process figures for the final methodology."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from train_boosted_classifier_two_stage import train_boosted_classifier
from train_personalized_two_stage import predict_personal_regressors, train_personal_regressors
from train_two_stage import classifier_metrics, prepare_data, set_seed
from device import get_training_device


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs"
FINAL_FIGURE_DIR = ROOT / "Research_Results" / "final_figures"
TABLE_DIR = ROOT / "Research_Results" / "tables"
INPUT_PATH = ROOT / "processed" / "supervised_top100_context_hourly.csv"


def plot_federated_classifier_learning() -> None:
    history_path = OUTPUT_DIR / "personalized_two_stage_base_clientstats_local50_seed42.json"
    data = json.loads(history_path.read_text(encoding="utf-8"))
    history = pd.DataFrame(data["classifier_history"])
    history.to_csv(TABLE_DIR / "federated_classifier_learning_history.csv", index=False)

    plt.figure(figsize=(8, 5))
    plt.plot(history["round"], history["val_active_pr_auc"], marker="o", label="PR-AUC")
    plt.plot(history["round"], history["val_active_f1"], marker="o", label="F1")
    plt.xlabel("Federated round")
    plt.ylabel("Validation score")
    plt.ylim(0.3, 0.52)
    plt.title("Federated Active-Event Classifier Learning")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FINAL_FIGURE_DIR / "11_federated_classifier_learning.png", dpi=220)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(history["communication_mb"], history["val_active_pr_auc"], marker="o", color="#4C78A8")
    plt.xlabel("Communication cost (MB)")
    plt.ylabel("Validation PR-AUC")
    plt.title("Classifier Learning vs Communication Cost")
    plt.tight_layout()
    plt.savefig(FINAL_FIGURE_DIR / "12_classifier_pr_auc_vs_communication.png", dpi=220)
    plt.close()


def plot_boosted_classifier_learning() -> None:
    data = prepare_data(INPUT_PATH, "calendar", True)
    rows = []
    for max_iter in [10, 20, 40, 80, 120, 160]:
        model = train_boosted_classifier(data["x_train"], data["y_train_active"], max_iter, 42)
        prob = model.predict_proba(data["x_val"])[:, 1].astype(np.float32)
        metrics = classifier_metrics(prob, data["y_val_active"])
        rows.append({"max_iter": max_iter, **metrics})
        print(f"boosted max_iter={max_iter} val_pr_auc={metrics['pr_auc']:.4f} val_f1={metrics['f1']:.4f}")
    frame = pd.DataFrame(rows)
    frame.to_csv(TABLE_DIR / "boosted_classifier_learning_curve.csv", index=False)

    plt.figure(figsize=(8, 5))
    plt.plot(frame["max_iter"], frame["pr_auc"], marker="o", label="PR-AUC")
    plt.plot(frame["max_iter"], frame["f1"], marker="o", label="F1")
    plt.xlabel("Boosting iterations")
    plt.ylabel("Validation score")
    plt.ylim(0.35, 0.52)
    plt.title("Boosted Active-Event Classifier Learning")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FINAL_FIGURE_DIR / "13_boosted_classifier_learning.png", dpi=220)
    plt.close()


def plot_local_regressor_learning_proxy() -> None:
    # This uses the already trained final data split and reports how local positive-only
    # regressors improve with more local epochs. It is a compact learning-process proxy
    # for the personalized positive-demand stage.
    device = get_training_device()
    data = prepare_data(INPUT_PATH, "calendar", True)
    rows = []
    for epochs in [1, 3, 6, 12, 25, 50]:
        regressors = train_personal_regressors(data, epochs, 512, device)
        pred = predict_personal_regressors(regressors, data["val_df"], data["x_val"], device, 512)
        active = data["y_val_raw"] > 1e-6
        error = pred[active] - data["y_val_raw"][active]
        rows.append(
            {
                "local_epochs": epochs,
                "val_active_mae": float(np.mean(np.abs(error))),
                "val_active_rmse": float(np.sqrt(np.mean(error**2))),
                "val_active_mean_predicted": float(np.mean(pred[active])),
                "val_active_mean_actual": float(np.mean(data["y_val_raw"][active])),
            }
        )
        print(f"local_epochs={epochs} val_active_mae={rows[-1]['val_active_mae']:.4f}")
    frame = pd.DataFrame(rows)
    frame.to_csv(TABLE_DIR / "local_positive_regressor_learning_curve.csv", index=False)

    plt.figure(figsize=(8, 5))
    plt.plot(frame["local_epochs"], frame["val_active_mae"], marker="o", color="#F58518")
    plt.xlabel("Local positive-regressor epochs")
    plt.ylabel("Validation active-hour MAE (kWh)")
    plt.title("Personalized Positive-Demand Regressor Learning")
    plt.tight_layout()
    plt.savefig(FINAL_FIGURE_DIR / "14_local_regressor_learning.png", dpi=220)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(frame["local_epochs"], frame["val_active_mean_predicted"], marker="o", label="Predicted")
    plt.axhline(frame["val_active_mean_actual"].iloc[0], color="black", linestyle="--", label="Actual")
    plt.xlabel("Local positive-regressor epochs")
    plt.ylabel("Mean demand during active validation hours (kWh)")
    plt.title("Local Regressor Active-Demand Calibration")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FINAL_FIGURE_DIR / "15_local_regressor_active_mean_learning.png", dpi=220)
    plt.close()


def main() -> None:
    set_seed(42)
    FINAL_FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    plot_federated_classifier_learning()
    plot_boosted_classifier_learning()
    plot_local_regressor_learning_proxy()
    print(f"Wrote learning-process figures to {FINAL_FIGURE_DIR}")


if __name__ == "__main__":
    main()
