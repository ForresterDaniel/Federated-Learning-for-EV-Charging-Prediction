"""Export per-epoch/per-round histories embedded in result JSON files."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs"


def export(input_dir: Path, output_path: Path) -> None:
    rows = []
    for path in sorted(input_dir.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        for item in data.get("history", []):
            row = {
                "file": path.name,
                "model": data.get("model", ""),
                "client_split": data.get("client_split", ""),
                "clients": data.get("clients", ""),
                "target_transform": data.get("target_transform", ""),
                "loss": data.get("loss", ""),
                "client_stats": data.get("client_stats", ""),
                **item,
            }
            rows.append(row)

    fieldnames = sorted({key for row in rows for key in row})
    output_path.parent.mkdir(exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} history rows to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR / "training_histories.csv")
    args = parser.parse_args()
    export(args.input_dir, args.output)


if __name__ == "__main__":
    main()

