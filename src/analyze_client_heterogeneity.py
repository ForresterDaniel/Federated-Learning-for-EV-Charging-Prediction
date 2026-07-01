"""Analyze non-IID demand differences across charge-point clients."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "processed"
OUTPUT_DIR = ROOT / "outputs"


def analyze(input_path: Path, output_path: Path) -> None:
    data = pd.read_csv(
        input_path,
        usecols=["client_id", "site_name", "energy_kwh", "target_energy_kwh"],
        dtype={"client_id": str, "site_name": str},
        low_memory=False,
    )

    grouped = data.groupby("client_id", dropna=False).agg(
        site_name=("site_name", "first"),
        rows=("energy_kwh", "size"),
        mean_energy_kwh=("energy_kwh", "mean"),
        std_energy_kwh=("energy_kwh", "std"),
        median_energy_kwh=("energy_kwh", "median"),
        max_energy_kwh=("energy_kwh", "max"),
        zero_demand_share=("energy_kwh", lambda series: float((series == 0).mean())),
        target_mean_kwh=("target_energy_kwh", "mean"),
    )
    grouped = grouped.reset_index().sort_values("mean_energy_kwh", ascending=False)

    output_path.parent.mkdir(exist_ok=True)
    grouped.to_csv(output_path, index=False)

    print(f"Wrote {len(grouped)} client rows to {output_path}")
    print("Top clients by mean hourly energy:")
    print(
        grouped[
            ["client_id", "site_name", "mean_energy_kwh", "std_energy_kwh", "zero_demand_share"]
        ]
        .head(10)
        .to_string(index=False)
    )
    print()
    print("Distribution summary:")
    print(grouped[["mean_energy_kwh", "std_energy_kwh", "zero_demand_share"]].describe().to_string())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=PROCESSED_DIR / "supervised_top50_hourly.csv")
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR / "client_heterogeneity_top50.csv")
    args = parser.parse_args()
    analyze(args.input, args.output)


if __name__ == "__main__":
    main()

