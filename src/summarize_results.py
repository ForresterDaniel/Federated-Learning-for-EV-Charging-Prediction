"""Summarize experiment JSON files into a CSV table."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs"


FIELDS = [
    "file",
    "model",
    "mae",
    "rmse",
    "mape_nonzero",
    "device",
    "clients",
    "client_split",
    "epochs",
    "rounds",
    "best_round",
    "best_epoch",
    "best_val_mae",
    "local_epochs",
    "target_transform",
    "loss",
    "client_stats",
    "feature_count",
    "communication_mb",
    "selected_communication_mb",
    "accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "pr_auc",
    "peak_percentile",
    "best_f1_threshold",
    "best_f1",
    "selected_threshold",
    "selected_precision",
    "selected_recall",
    "selected_f1",
    "train_rows",
    "test_rows",
    "split_time",
]


def flatten_result(path: Path) -> list[dict[str, object]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if "baselines" not in data:
        row = {field: data.get(field, "") for field in FIELDS}
        row["file"] = path.name
        if not row["clients"]:
            match = re.search(r"top(\d+)", path.name)
            if match:
                row["clients"] = int(match.group(1))
        return [row]

    rows = []
    for name, metrics in data["baselines"].items():
        row = {field: "" for field in FIELDS}
        row.update(metrics)
        row["file"] = path.name
        row["model"] = name
        row["test_rows"] = data.get("test_rows", "")
        row["split_time"] = data.get("split_time", "")
        rows.append(row)
    return rows


def summarize(input_dir: Path, output_path: Path) -> None:
    rows = []
    for path in sorted(input_dir.glob("*.json")):
        rows.extend(flatten_result(path))

    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} rows to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR / "experiment_summary.csv")
    args = parser.parse_args()
    summarize(args.input_dir, args.output)


if __name__ == "__main__":
    main()
