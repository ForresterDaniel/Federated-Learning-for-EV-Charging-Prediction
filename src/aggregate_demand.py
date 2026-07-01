"""Aggregate normalized sessions into station-level demand time series."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "processed"


def bucket_time(value: str, frequency: str) -> str:
    timestamp = datetime.fromisoformat(value)
    if frequency == "hourly":
        return timestamp.replace(minute=0, second=0, microsecond=0).isoformat(timespec="hours")
    if frequency == "daily":
        return timestamp.date().isoformat()
    raise ValueError(f"Unsupported frequency: {frequency}")


def aggregate(input_path: Path, output_path: Path, frequency: str, client_column: str) -> int:
    totals: dict[tuple[str, str], dict[str, float]] = defaultdict(
        lambda: {"energy_kwh": 0.0, "session_count": 0.0, "duration_seconds": 0.0}
    )
    client_names: dict[str, str] = {}

    with input_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            client_id = row[client_column].strip()
            start_time = row["start_time"].strip()
            if not client_id or not start_time:
                continue

            try:
                energy = float(row["energy_kwh"])
            except ValueError:
                continue

            try:
                duration = float(row["duration_seconds"] or 0)
            except ValueError:
                duration = 0.0

            time_bucket = bucket_time(start_time, frequency)
            key = (client_id, time_bucket)
            totals[key]["energy_kwh"] += energy
            totals[key]["session_count"] += 1
            totals[key]["duration_seconds"] += duration
            client_names.setdefault(client_id, row.get("site_name", ""))

    output_path.parent.mkdir(exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "client_id",
                "site_name",
                "time_bucket",
                "frequency",
                "energy_kwh",
                "session_count",
                "duration_seconds",
            ],
        )
        writer.writeheader()
        for (client_id, time_bucket), values in sorted(totals.items(), key=lambda item: (item[0][0], item[0][1])):
            writer.writerow(
                {
                    "client_id": client_id,
                    "site_name": client_names.get(client_id, ""),
                    "time_bucket": time_bucket,
                    "frequency": frequency,
                    "energy_kwh": round(values["energy_kwh"], 6),
                    "session_count": int(values["session_count"]),
                    "duration_seconds": int(round(values["duration_seconds"])),
                }
            )

    return len(totals)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=PROCESSED_DIR / "session_events.csv")
    parser.add_argument("--output", type=Path, default=PROCESSED_DIR / "station_demand_hourly.csv")
    parser.add_argument("--frequency", choices=["hourly", "daily"], default="hourly")
    parser.add_argument("--client-column", choices=["charge_point_id", "site_name"], default="charge_point_id")
    args = parser.parse_args()

    rows = aggregate(args.input, args.output, args.frequency, args.client_column)
    print(f"Aggregated {rows:,} {args.frequency} demand rows.")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()

