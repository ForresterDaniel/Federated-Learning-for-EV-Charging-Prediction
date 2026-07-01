"""Create grouped mean/std summaries for repeated experiment runs."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs"


GROUP_COLUMNS = [
    "model",
    "target_transform",
    "loss",
    "client_stats",
    "clients",
    "epochs",
    "rounds",
    "local_epochs",
]
METRIC_COLUMNS = [
    "mae",
    "rmse",
    "mape_nonzero",
    "communication_mb",
    "accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "pr_auc",
    "best_f1",
    "selected_f1",
]


def summarize(input_path: Path, output_path: Path) -> None:
    data = pd.read_csv(input_path)
    for column in METRIC_COLUMNS:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    grouped = (
        data.groupby(GROUP_COLUMNS, dropna=False)[METRIC_COLUMNS]
        .agg(["count", "mean", "std"])
        .reset_index()
    )
    grouped.columns = [
        "_".join(part for part in column if part).rstrip("_")
        if isinstance(column, tuple)
        else column
        for column in grouped.columns
    ]

    output_path.parent.mkdir(exist_ok=True)
    grouped.to_csv(output_path, index=False)
    print(f"Wrote {len(grouped)} grouped rows to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=OUTPUT_DIR / "experiment_summary.csv")
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR / "experiment_grouped_summary.csv")
    args = parser.parse_args()
    summarize(args.input, args.output)


if __name__ == "__main__":
    main()
