"""Normalize raw monthly session files into one canonical CSV.

The raw files use several schema variants and include both CSV and XLSX files.
This script streams rows and writes a common table suitable for aggregation and
forecasting experiments.
"""

from __future__ import annotations

import argparse
import csv
import re
import zipfile
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterable
from xml.etree import ElementTree as ET

from data_audit import DATA_DIR, OUTPUT_DIR, audit_files, normalize_column


ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "processed"
EXCEL_EPOCH = datetime(1899, 12, 30)

OUTPUT_COLUMNS = [
    "source_file",
    "site_name",
    "charge_point_id",
    "connector_type",
    "connector_id",
    "currency",
    "amount",
    "energy_kwh",
    "duration_seconds",
    "start_time",
]

COLUMN_ALIASES = {
    "site_name": {"site", "site_name"},
    "charge_point_id": {"cp_id", "cpid", "charging_point_id", "display_id", "sdr_id"},
    "connector_type": {"connector_type", "charging_type"},
    "connector_id": {"connector", "connector_id", "connecto_id"},
    "currency": {"currency", "curr"},
    "amount": {"amount", "amt"},
    "energy_kwh": {"consum_kwh", "consum", "consumed"},
    "duration_seconds": {"duration"},
    "start_time": {"start", "start_time", "starttime"},
}


def canonical_header_map(headers: list[str]) -> dict[str, int]:
    normalized = [normalize_column(header) for header in headers]
    mapping: dict[str, int] = {}
    for canonical, aliases in COLUMN_ALIASES.items():
        for index, header in enumerate(normalized):
            if header in aliases:
                mapping[canonical] = index
                break
    return mapping


def clean_text(value: str) -> str:
    return str(value).strip()


def parse_float(value: str) -> str:
    value = clean_text(value).replace(",", "")
    if not value:
        return ""
    try:
        return str(float(value))
    except ValueError:
        return ""


def parse_start_time(value: str) -> str:
    value = clean_text(value)
    if not value:
        return ""

    try:
        serial = float(value)
        if serial > 10_000:
            return (EXCEL_EPOCH + timedelta(days=serial)).isoformat(timespec="minutes")
    except ValueError:
        pass

    for fmt in ("%d/%m/%Y %H:%M", "%d/%m/%Y %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            return datetime.strptime(value, fmt).isoformat(timespec="minutes")
        except ValueError:
            continue
    return ""


def parse_duration_seconds(value: str) -> str:
    value = clean_text(value)
    if not value:
        return ""

    try:
        numeric = float(value)
        if 0 <= numeric < 100:
            return str(round(numeric * 24 * 60 * 60))
    except ValueError:
        pass

    match = re.fullmatch(r"(?:(\d+)\s+days?,?\s*)?(\d{1,3}):(\d{2}):(\d{2})", value)
    if match:
        days = int(match.group(1) or 0)
        hours = int(match.group(2))
        minutes = int(match.group(3))
        seconds = int(match.group(4))
        return str(days * 86400 + hours * 3600 + minutes * 60 + seconds)
    return ""


def csv_rows(path: Path) -> Iterable[list[str]]:
    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
        sample = handle.read(4096)
        handle.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample)
        except csv.Error:
            dialect = csv.excel
        yield from csv.reader(handle, dialect)


def _column_number(cell_ref: str) -> int:
    letters = "".join(ch for ch in cell_ref if ch.isalpha())
    number = 0
    for letter in letters.upper():
        number = number * 26 + ord(letter) - 64
    return number


def _shared_strings(zipped: zipfile.ZipFile) -> list[str]:
    if "xl/sharedStrings.xml" not in zipped.namelist():
        return []

    namespace = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    root = ET.fromstring(zipped.read("xl/sharedStrings.xml"))
    values: list[str] = []
    for item in root.findall(namespace + "si"):
        values.append("".join(text.text or "" for text in item.iter(namespace + "t")))
    return values


def xlsx_rows(path: Path) -> Iterable[list[str]]:
    namespace = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    with zipfile.ZipFile(path) as zipped:
        shared_strings = _shared_strings(zipped)
        sheet_path = "xl/worksheets/sheet1.xml"
        if sheet_path not in zipped.namelist():
            return

        for event, element in ET.iterparse(zipped.open(sheet_path), events=("end",)):
            if element.tag != namespace + "row":
                continue

            row: list[str] = []
            for cell in element.findall(namespace + "c"):
                index = _column_number(cell.attrib.get("r", "A"))
                while len(row) < index - 1:
                    row.append("")

                cell_type = cell.attrib.get("t")
                value_node = cell.find(namespace + "v")
                value = "" if value_node is None else value_node.text or ""
                if cell_type == "s" and value:
                    value = shared_strings[int(value)]
                elif cell_type == "inlineStr":
                    inline = cell.find(namespace + "is")
                    value = "" if inline is None else "".join(text.text or "" for text in inline.iter(namespace + "t"))
                row.append(value)

            yield row
            element.clear()


def source_rows(path: Path) -> Iterable[list[str]]:
    if path.suffix.lower() == ".csv":
        yield from csv_rows(path)
    elif path.suffix.lower() in {".xlsx", ".xls"}:
        yield from xlsx_rows(path)


def normalize_row(source_file: str, row: list[str], mapping: dict[str, int]) -> dict[str, str]:
    def get(column: str) -> str:
        index = mapping.get(column)
        if index is None or index >= len(row):
            return ""
        return clean_text(row[index])

    return {
        "source_file": source_file,
        "site_name": get("site_name"),
        "charge_point_id": get("charge_point_id"),
        "connector_type": get("connector_type").lower(),
        "connector_id": get("connector_id"),
        "currency": get("currency").lower(),
        "amount": parse_float(get("amount")),
        "energy_kwh": parse_float(get("energy_kwh")),
        "duration_seconds": parse_duration_seconds(get("duration_seconds")),
        "start_time": parse_start_time(get("start_time")),
    }


def normalize_sessions(
    output_path: Path,
    limit_files: int | None = None,
    max_energy_kwh: float | None = 500.0,
    progress_every: int = 50_000,
    csv_only: bool = False,
) -> tuple[int, int, int]:
    audits = [audit for audit in audit_files() if audit.kind == "sessions"]
    if csv_only:
        audits = [audit for audit in audits if audit.path.suffix.lower() == ".csv"]
    if limit_files is not None:
        audits = audits[:limit_files]

    output_path.parent.mkdir(exist_ok=True)
    files_written = 0
    rows_written = 0
    rows_skipped_outlier = 0

    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()

        for file_index, audit in enumerate(audits, start=1):
            print(f"[{file_index}/{len(audits)}] Processing {audit.path.name}", flush=True)
            rows = iter(source_rows(audit.path))
            headers = next(rows, [])
            mapping = canonical_header_map(headers)
            required = {"charge_point_id", "energy_kwh", "start_time"}
            if not required.issubset(mapping):
                print(f"Skipping {audit.path.name}: missing {sorted(required - set(mapping))}", flush=True)
                continue

            files_written += 1
            file_rows_written = 0
            file_rows_skipped_outlier = 0
            for row in rows:
                normalized = normalize_row(audit.path.name, row, mapping)
                if normalized["start_time"] and normalized["energy_kwh"]:
                    if max_energy_kwh is not None and float(normalized["energy_kwh"]) > max_energy_kwh:
                        rows_skipped_outlier += 1
                        file_rows_skipped_outlier += 1
                        continue
                    writer.writerow(normalized)
                    rows_written += 1
                    file_rows_written += 1
                    if progress_every > 0 and file_rows_written % progress_every == 0:
                        print(
                            f"  wrote {file_rows_written:,} rows from this file "
                            f"({rows_written:,} total)",
                            flush=True,
                        )

            print(
                f"  done: {file_rows_written:,} rows, "
                f"{file_rows_skipped_outlier:,} outliers skipped",
                flush=True,
            )

    return files_written, rows_written, rows_skipped_outlier


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=PROCESSED_DIR / "session_events.csv",
        help="Output CSV path.",
    )
    parser.add_argument(
        "--limit-files",
        type=int,
        default=None,
        help="Optional limit for quick test runs.",
    )
    parser.add_argument(
        "--max-energy-kwh",
        type=float,
        default=500.0,
        help="Drop sessions above this kWh value. Use 0 to disable.",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=50_000,
        help="Print progress after this many rows per source file. Use 0 to disable row progress.",
    )
    parser.add_argument(
        "--csv-only",
        action="store_true",
        help="Normalize CSV session files only. Useful for a faster first modelling dataset.",
    )
    args = parser.parse_args()

    max_energy_kwh = None if args.max_energy_kwh == 0 else args.max_energy_kwh
    files_written, rows_written, rows_skipped_outlier = normalize_sessions(
        args.output,
        args.limit_files,
        max_energy_kwh,
        args.progress_every,
        args.csv_only,
    )
    print(f"Normalized {rows_written:,} rows from {files_written} files.")
    print(f"Skipped {rows_skipped_outlier:,} energy outlier rows.")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
