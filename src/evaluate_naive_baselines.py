"""Evaluate simple forecasting baselines on the supervised dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from train_centralized import TARGET, metrics


ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "processed"
OUTPUT_DIR = ROOT / "outputs"


BASELINES = {
    "last_hour": "lag_1h",
    "same_hour_yesterday": "lag_24h",
    "same_hour_last_week": "lag_168h",
    "rolling_24h_mean": "rolling_24h_mean",
    "rolling_168h_mean": "rolling_168h_mean",
}


def evaluate(input_path: Path, output_path: Path) -> None:
    data = pd.read_csv(
        input_path,
        parse_dates=["time_bucket"],
        dtype={"client_id": str, "site_name": str},
        low_memory=False,
    )
    split_time = data["time_bucket"].quantile(0.8)
    test_df = data[data["time_bucket"] > split_time].copy()
    y_true = test_df[TARGET].to_numpy(np.float32)

    results = {
        "split_time": str(split_time),
        "test_rows": int(len(test_df)),
        "baselines": {},
    }
    for name, column in BASELINES.items():
        pred = test_df[column].to_numpy(np.float32)
        results["baselines"][name] = metrics(pred, y_true)

    output_path.parent.mkdir(exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=PROCESSED_DIR / "supervised_top50_hourly.csv")
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR / "naive_top50_metrics.json")
    args = parser.parse_args()
    evaluate(args.input, args.output)


if __name__ == "__main__":
    main()

