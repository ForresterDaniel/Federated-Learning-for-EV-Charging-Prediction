"""Audit raw ChargePlace Scotland files before modelling.

This script intentionally uses only the Python standard library so it can run
before the full ML environment is installed.
"""

from __future__ import annotations

import csv
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "Data"
OUTPUT_DIR = ROOT / "outputs"

SESSION_HINTS = ("session", "sessions")
CP_HINTS = ("cp-report", "uptime", "charge-point", "monthy_cp_report", "monthly-charge-point")


@dataclass
class FileAudit:
    path: Path
    kind: str
    extension: str
    rows_estimate: int | str
    columns: list[str]
    first_data_row: list[str]


def classify_file(path: Path, columns: list[str]) -> str:
    normalized = {normalize_column(column) for column in columns}
    session_markers = {"start", "start_time", "starttime"} & normalized
    energy_markers = {"consum", "consum_kwh", "consumed"} & normalized
    station_markers = {"site", "site_name", "cp_id", "cpid", "charging_point_id"} & normalized
    report_markers = {"reliability", "uptime", "mins_in_month", "chargers_total"} & normalized

    if session_markers and energy_markers and station_markers:
        return "sessions"
    if report_markers:
        return "charge_point_report"

    name = path.name.lower()
    if any(hint in name for hint in SESSION_HINTS):
        return "sessions"
    if any(hint in name for hint in CP_HINTS):
        return "charge_point_report"
    return "other"


def read_csv_preview(path: Path) -> tuple[int, list[str], list[str]]:
    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
        sample = handle.read(4096)
        handle.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample)
        except csv.Error:
            dialect = csv.excel
        reader = csv.reader(handle, dialect)
        header = next(reader, [])
        first_row = next(reader, [])

    with path.open("rb") as handle:
        row_count = max(sum(1 for _ in handle) - 1, 0)

    return row_count, header, first_row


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


def _read_xlsx_rows(path: Path, limit: int = 2) -> list[list[str]]:
    namespace = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    rows: list[list[str]] = []

    with zipfile.ZipFile(path) as zipped:
        shared_strings = _shared_strings(zipped)
        sheet_path = "xl/worksheets/sheet1.xml"
        if sheet_path not in zipped.namelist():
            return rows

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

            rows.append(row)
            element.clear()
            if len(rows) >= limit:
                break

    return rows


def read_xlsx_preview(path: Path) -> tuple[str, list[str], list[str]]:
    rows = _read_xlsx_rows(path)
    header = rows[0] if rows else []
    first_row = rows[1] if len(rows) > 1 else []
    return "xlsx_not_counted", header, first_row


def normalize_column(column: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", column.strip().lower()).strip("_")


def audit_files() -> list[FileAudit]:
    audits: list[FileAudit] = []
    for path in sorted(DATA_DIR.iterdir()):
        if path.suffix.lower() not in {".csv", ".xlsx", ".xls"}:
            continue

        if path.suffix.lower() == ".csv":
            rows, columns, first_row = read_csv_preview(path)
        else:
            rows, columns, first_row = read_xlsx_preview(path)

        audits.append(
            FileAudit(
                path=path,
                kind=classify_file(path, columns),
                extension=path.suffix.lower().lstrip("."),
                rows_estimate=rows,
                columns=columns,
                first_data_row=first_row,
            )
        )
    return audits


def write_inventory(audits: list[FileAudit]) -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    inventory_path = OUTPUT_DIR / "data_inventory.csv"
    with inventory_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "file",
                "kind",
                "extension",
                "rows_estimate",
                "column_count",
                "columns",
                "first_data_row",
            ],
        )
        writer.writeheader()
        for audit in audits:
            writer.writerow(
                {
                    "file": audit.path.name,
                    "kind": audit.kind,
                    "extension": audit.extension,
                    "rows_estimate": audit.rows_estimate,
                    "column_count": len(audit.columns),
                    "columns": " | ".join(audit.columns),
                    "first_data_row": " | ".join(audit.first_data_row),
                }
            )


def write_session_schema_summary(audits: list[FileAudit]) -> None:
    summary_path = OUTPUT_DIR / "session_schema_summary.csv"
    session_audits = [audit for audit in audits if audit.kind == "sessions"]

    all_columns = sorted({normalize_column(column) for audit in session_audits for column in audit.columns if column})
    with summary_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["file", "rows_estimate", *all_columns])
        for audit in session_audits:
            normalized = {normalize_column(column) for column in audit.columns}
            writer.writerow(
                [
                    audit.path.name,
                    audit.rows_estimate,
                    *["yes" if column in normalized else "" for column in all_columns],
                ]
            )


def main() -> None:
    audits = audit_files()
    write_inventory(audits)
    write_session_schema_summary(audits)

    session_files = [audit for audit in audits if audit.kind == "sessions"]
    report_files = [audit for audit in audits if audit.kind == "charge_point_report"]
    csv_session_rows = sum(
        int(audit.rows_estimate)
        for audit in session_files
        if isinstance(audit.rows_estimate, int)
    )

    print(f"Audited {len(audits)} data files.")
    print(f"Session files: {len(session_files)}")
    print(f"Charge-point/report files: {len(report_files)}")
    print(f"Rows in CSV session files only: {csv_session_rows:,}")
    print(f"Wrote {OUTPUT_DIR / 'data_inventory.csv'}")
    print(f"Wrote {OUTPUT_DIR / 'session_schema_summary.csv'}")


if __name__ == "__main__":
    main()
