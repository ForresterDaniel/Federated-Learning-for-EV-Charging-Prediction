"""Plot FedAvg convergence curves from exported histories."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs"


def plot(input_path: Path, output_dir: Path) -> None:
    data = pd.read_csv(input_path)
    fed = data[(data["model"] == "fedavg_mlp") & data["round"].notna()].copy()
    if fed.empty:
        print("No FedAvg history rows found.")
        return

    output_dir.mkdir(exist_ok=True)
    for metric in ["val_mae", "val_rmse", "val_mape_nonzero"]:
        plt.figure(figsize=(8, 5))
        for label, group in fed.groupby(["file", "client_split"], dropna=False):
            file_name, split = label
            name = f"{split or 'unknown'}: {file_name.replace('.json', '')}"
            plt.plot(group["round"], group[metric], marker="o", label=name)
        plt.xlabel("Federated round")
        plt.ylabel(metric.replace("_", " ").upper())
        plt.legend(fontsize=7)
        plt.tight_layout()
        out = output_dir / f"fedavg_convergence_{metric}.png"
        plt.savefig(out, dpi=180)
        plt.close()
        print(f"Wrote {out}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=OUTPUT_DIR / "training_histories.csv")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR / "figures")
    args = parser.parse_args()
    plot(args.input, args.output_dir)


if __name__ == "__main__":
    main()

