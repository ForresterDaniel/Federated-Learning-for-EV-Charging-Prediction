"""Strong tabular baseline using histogram gradient-boosted trees.

This is not a federated model. It is a high-accuracy centralized benchmark for
the engineered lag/rolling demand features.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.preprocessing import OrdinalEncoder

from train_centralized import (
    FEATURES,
    TARGET,
    add_client_stats_many,
    chronological_split,
    inverse_transform_target,
    metrics,
    transform_target,
)


ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "processed"
OUTPUT_DIR = ROOT / "outputs"

EXTRA_FEATURES = [
    "rolling_24h_max",
    "rolling_168h_max",
    "trend_1h_vs_24h",
]


def available_features(data: pd.DataFrame) -> list[str]:
    return [*FEATURES, *[feature for feature in EXTRA_FEATURES if feature in data.columns]]


def add_client_code(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame, features: list[str]):
    encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    train_df = train_df.copy()
    val_df = val_df.copy()
    test_df = test_df.copy()
    train_df["client_code"] = encoder.fit_transform(train_df[["client_id"]]).astype(np.float32)
    val_df["client_code"] = encoder.transform(val_df[["client_id"]]).astype(np.float32)
    test_df["client_code"] = encoder.transform(test_df[["client_id"]]).astype(np.float32)
    return train_df, val_df, test_df, [*features, "client_code"], encoder


def train(args) -> None:
    data = pd.read_csv(
        args.input,
        parse_dates=["time_bucket"],
        dtype={"client_id": str, "site_name": str},
        low_memory=False,
    )
    data[TARGET] = data[TARGET].clip(lower=0.0)

    train_df, val_df, test_df, train_end, test_start = chronological_split(data)
    features = available_features(data)
    if args.client_stats:
        train_df, (val_df, test_df), features = add_client_stats_many(train_df, [val_df, test_df], features)
    if args.client_code:
        train_df, val_df, test_df, features, encoder = add_client_code(train_df, val_df, test_df, features)
    else:
        encoder = None

    x_train = train_df[features].to_numpy(np.float32)
    y_train = transform_target(train_df[TARGET].to_numpy(np.float32), args.target_transform)
    x_val = val_df[features].to_numpy(np.float32)
    y_val = val_df[TARGET].to_numpy(np.float32)
    x_test = test_df[features].to_numpy(np.float32)
    y_test = test_df[TARGET].to_numpy(np.float32)

    model = HistGradientBoostingRegressor(
        loss=args.loss,
        learning_rate=args.learning_rate,
        max_iter=args.max_iter,
        max_leaf_nodes=args.max_leaf_nodes,
        l2_regularization=args.l2,
        random_state=args.seed,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=args.n_iter_no_change,
        verbose=1,
    )
    model.fit(x_train, y_train)

    val_pred = inverse_transform_target(model.predict(x_val), args.target_transform)
    test_pred = inverse_transform_target(model.predict(x_test), args.target_transform)
    val_metrics = metrics(val_pred, y_val)
    test_metrics = metrics(test_pred, y_test)

    result = {
        **test_metrics,
        "model": "hist_gradient_boosting",
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "test_rows": int(len(test_df)),
        "train_end": str(train_end),
        "test_start": str(test_start),
        "target_transform": args.target_transform,
        "loss": args.loss,
        "client_stats": args.client_stats,
        "client_code": args.client_code,
        "feature_count": len(features),
        "features": features,
        "max_iter": args.max_iter,
        "actual_iterations": int(model.n_iter_),
        "learning_rate": args.learning_rate,
        "max_leaf_nodes": args.max_leaf_nodes,
        "l2": args.l2,
        "seed": args.seed,
        "val_mae": val_metrics["mae"],
        "val_rmse": val_metrics["rmse"],
        "val_mape_nonzero": val_metrics["mape_nonzero"],
    }

    args.output.parent.mkdir(exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    if args.model_output:
        args.model_output.parent.mkdir(exist_ok=True)
        joblib.dump({"model": model, "features": features, "client_encoder": encoder, "config": result}, args.model_output)

    if args.permutation_importance:
        rng = np.random.default_rng(args.seed)
        sample_size = min(args.permutation_sample, len(x_val))
        sample_idx = rng.choice(len(x_val), size=sample_size, replace=False)
        importance = permutation_importance(
            model,
            x_val[sample_idx],
            transform_target(y_val[sample_idx], args.target_transform),
            n_repeats=5,
            random_state=args.seed,
            scoring="neg_mean_absolute_error",
        )
        importance_rows = sorted(
            zip(features, importance.importances_mean, importance.importances_std),
            key=lambda row: row[1],
            reverse=True,
        )
        importance_path = args.output.with_name(args.output.stem + "_feature_importance.csv")
        pd.DataFrame(importance_rows, columns=["feature", "importance_mean", "importance_std"]).to_csv(
            importance_path,
            index=False,
        )
        top = importance_rows[:15]
        plt.figure(figsize=(9, 5))
        plt.barh([row[0] for row in reversed(top)], [row[1] for row in reversed(top)])
        plt.xlabel("Permutation importance")
        plt.tight_layout()
        fig_path = args.output.with_name(args.output.stem + "_feature_importance.png")
        plt.savefig(fig_path, dpi=180)
        plt.close()

    print(json.dumps(result, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=PROCESSED_DIR / "supervised_top100_hourly.csv")
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR / "boosted_trees_metrics.json")
    parser.add_argument("--model-output", type=Path, default=None)
    parser.add_argument("--target-transform", choices=["raw", "log1p"], default="log1p")
    parser.add_argument("--loss", choices=["squared_error", "absolute_error"], default="squared_error")
    parser.add_argument("--max-iter", type=int, default=300)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--max-leaf-nodes", type=int, default=31)
    parser.add_argument("--l2", type=float, default=0.0)
    parser.add_argument("--n-iter-no-change", type=int, default=20)
    parser.add_argument("--client-stats", action="store_true")
    parser.add_argument("--client-code", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--permutation-importance", action="store_true")
    parser.add_argument("--permutation-sample", type=int, default=50000)
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
