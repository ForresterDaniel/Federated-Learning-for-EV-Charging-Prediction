"""Build a supervised hourly forecasting dataset for the most active clients."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "processed"
DATA_DIR = ROOT / "Data"

SCOTLAND_BANK_HOLIDAYS = {
    # GOV.UK Scotland bank holidays covering the project data period.
    "2022-01-03",
    "2022-01-04",
    "2022-04-15",
    "2022-05-02",
    "2022-06-02",
    "2022-06-03",
    "2022-08-01",
    "2022-09-19",
    "2022-11-30",
    "2022-12-26",
    "2022-12-27",
    "2023-01-02",
    "2023-01-03",
    "2023-04-07",
    "2023-05-01",
    "2023-05-08",
    "2023-05-29",
    "2023-08-07",
    "2023-11-30",
    "2023-12-25",
    "2023-12-26",
    "2024-01-01",
    "2024-01-02",
    "2024-03-29",
    "2024-05-06",
    "2024-05-27",
    "2024-08-05",
    "2024-12-02",
    "2024-12-25",
    "2024-12-26",
    "2025-01-01",
    "2025-01-02",
    "2025-04-18",
    "2025-05-05",
    "2025-05-26",
    "2025-08-04",
    "2025-12-01",
    "2025-12-25",
    "2025-12-26",
    "2026-01-01",
    "2026-01-02",
    "2026-04-03",
    "2026-05-04",
    "2026-05-25",
    "2026-08-03",
    "2026-11-30",
    "2026-12-25",
    "2026-12-28",
}

SITE_KEYWORDS = {
    "site_is_car_park": ("car park", "parking"),
    "site_is_transport": ("railway", "station", "airport", "ferry", "pier", "bus"),
    "site_is_retail": ("retail", "supermarket", "tesco", "asda", "aldi", "lidl", "morrisons", "shopping"),
    "site_is_hospital": ("hospital", "medical", "health"),
    "site_is_education": ("university", "college", "school", "campus"),
    "site_is_leisure": ("leisure", "hotel", "inn", "restaurant", "park", "centre"),
    "site_is_council": ("council", "library", "town hall", "community"),
}


def load_session_context(session_path: Path, selected_clients: pd.Index) -> pd.DataFrame:
    if not session_path.exists():
        return pd.DataFrame(index=pd.Index(selected_clients, name="client_id"))

    sessions = pd.read_csv(
        session_path,
        usecols=["charge_point_id", "connector_type", "connector_id"],
        dtype={"charge_point_id": str, "connector_type": str, "connector_id": str},
        low_memory=False,
    )
    sessions = sessions[sessions["charge_point_id"].isin(selected_clients)].copy()
    if sessions.empty:
        return pd.DataFrame(index=pd.Index(selected_clients, name="client_id"))

    connector_counts = (
        sessions.groupby("charge_point_id")
        .agg(
            connector_type_count=("connector_type", lambda values: values.fillna("").str.lower().nunique()),
            connector_id_count=("connector_id", lambda values: values.fillna("").nunique()),
        )
        .rename_axis("client_id")
    )
    type_share = pd.crosstab(
        sessions["charge_point_id"],
        sessions["connector_type"].fillna("unknown").str.lower().str.strip(),
        normalize="index",
    )
    type_share = type_share.rename(columns=lambda value: f"connector_share_{re.sub(r'[^a-z0-9]+', '_', value).strip('_')}")
    type_share = type_share.T.groupby(level=0).sum().T
    type_share = type_share.rename_axis("client_id")
    return connector_counts.join(type_share, how="outer").reindex(selected_clients).fillna(0.0)


def load_cp_report_context(selected_clients: pd.Index) -> pd.DataFrame:
    frames = []
    for path in DATA_DIR.glob("*.csv"):
        if "cp" not in path.name.lower() or "report" not in path.name.lower():
            continue
        try:
            frame = pd.read_csv(path, low_memory=False)
        except Exception:
            continue
        required = {"Display ID", "Number of sessions", "Power drawn (kWh)", "Number of faults"}
        if not required.issubset(frame.columns):
            continue
        columns = ["Display ID", "Number of sessions", "Power drawn (kWh)", "Number of faults"]
        if "Uptime" in frame.columns:
            columns.append("Uptime")
        if "Display category" in frame.columns:
            columns.append("Display category")
        frames.append(frame[columns].copy())

    if not frames:
        return pd.DataFrame(index=pd.Index(selected_clients, name="client_id"))

    reports = pd.concat(frames, ignore_index=True)
    reports["client_id"] = reports["Display ID"].astype(str).str.strip()
    reports = reports[reports["client_id"].isin(selected_clients)].copy()
    if reports.empty:
        return pd.DataFrame(index=pd.Index(selected_clients, name="client_id"))

    for column in ["Number of sessions", "Power drawn (kWh)", "Number of faults"]:
        reports[column] = pd.to_numeric(reports[column], errors="coerce").fillna(0.0)
    if "Uptime" in reports.columns:
        reports["Uptime"] = (
            reports["Uptime"].astype(str).str.rstrip("%").replace({"nan": np.nan}).astype(float) / 100.0
        )
    else:
        reports["Uptime"] = np.nan

    grouped = reports.groupby("client_id").agg(
        report_sessions_mean=("Number of sessions", "mean"),
        report_power_mean=("Power drawn (kWh)", "mean"),
        report_faults_mean=("Number of faults", "mean"),
        report_uptime_mean=("Uptime", "mean"),
    )
    grouped["report_faults_per_session"] = grouped["report_faults_mean"] / grouped["report_sessions_mean"].clip(lower=1.0)
    grouped = grouped.fillna(0.0)
    if "Display category" in reports.columns:
        public_share = (
            reports.assign(is_public=reports["Display category"].astype(str).str.lower().str.contains("public"))
            .groupby("client_id")["is_public"]
            .mean()
            .rename("report_public_share")
        )
        grouped = grouped.join(public_share, how="left")
    return grouped.reindex(selected_clients).fillna(0.0)


def add_calendar_features(data: pd.DataFrame) -> pd.DataFrame:
    dates = data["time_bucket"].dt.date.astype(str)
    dow = data["time_bucket"].dt.dayofweek
    month = data["time_bucket"].dt.month
    day = data["time_bucket"].dt.day
    data["is_weekend"] = (dow >= 5).astype(np.float32)
    data["is_friday"] = (dow == 4).astype(np.float32)
    data["is_monday"] = (dow == 0).astype(np.float32)
    data["is_scotland_bank_holiday"] = dates.isin(SCOTLAND_BANK_HOLIDAYS).astype(np.float32)
    data["is_christmas_period"] = ((month == 12) & (day >= 20) | ((month == 1) & (day <= 3))).astype(np.float32)
    data["is_summer_holiday_period"] = month.isin([7, 8]).astype(np.float32)
    data["is_easter_period"] = month.isin([3, 4]).astype(np.float32)
    holiday_dates = pd.to_datetime(sorted(SCOTLAND_BANK_HOLIDAYS))
    normalized_dates = data["time_bucket"].dt.normalize()
    if len(holiday_dates) > 0:
        date_values = normalized_dates.to_numpy(dtype="datetime64[D]")
        holiday_values = holiday_dates.to_numpy(dtype="datetime64[D]")
        insert_pos = np.searchsorted(holiday_values, date_values)
        prev_pos = np.clip(insert_pos - 1, 0, len(holiday_values) - 1)
        next_pos = np.clip(insert_pos, 0, len(holiday_values) - 1)
        days_since = (date_values - holiday_values[prev_pos]).astype("timedelta64[D]").astype(int)
        days_until = (holiday_values[next_pos] - date_values).astype("timedelta64[D]").astype(int)
        days_since[insert_pos == 0] = 999
        days_until[insert_pos == len(holiday_values)] = 999
        data["days_since_bank_holiday"] = np.clip(days_since, 0, 30).astype(np.float32)
        data["days_until_bank_holiday"] = np.clip(days_until, 0, 30).astype(np.float32)
    return data


def add_site_context(data: pd.DataFrame, selected_clients: pd.Index) -> pd.DataFrame:
    site_by_client = data.groupby("client_id")["site_name"].first().fillna("")
    context = pd.DataFrame(index=pd.Index(selected_clients, name="client_id"))
    site_lower = site_by_client.reindex(selected_clients).fillna("").str.lower()
    for feature, keywords in SITE_KEYWORDS.items():
        context[feature] = site_lower.apply(lambda value: any(keyword in value for keyword in keywords)).astype(np.float32)
    context["site_name_token_count"] = site_lower.str.replace(r"[^a-z0-9]+", " ", regex=True).str.split().str.len().fillna(0)
    context["client_id_is_numeric"] = pd.Series(selected_clients, index=selected_clients).str.fullmatch(r"\d+").fillna(False).astype(np.float32)
    context["client_id_has_uc_prefix"] = pd.Series(selected_clients, index=selected_clients).str.upper().str.startswith("UC").fillna(False).astype(np.float32)
    context["client_id_has_apt_prefix"] = pd.Series(selected_clients, index=selected_clients).str.upper().str.startswith("APT").fillna(False).astype(np.float32)

    session_context = load_session_context(PROCESSED_DIR / "session_events.csv", selected_clients)
    report_context = load_cp_report_context(selected_clients)
    context = context.join(session_context, how="left").join(report_context, how="left").fillna(0.0)
    return data.merge(context, left_on="client_id", right_index=True, how="left").fillna(0.0)


def build_dataset(input_path: Path, output_path: Path, top_clients: int) -> None:
    print(f"Reading {input_path}")
    demand = pd.read_csv(
        input_path,
        usecols=["client_id", "site_name", "time_bucket", "energy_kwh", "session_count", "duration_seconds"],
        dtype={"client_id": str, "site_name": str},
        low_memory=False,
    )
    demand["time_bucket"] = pd.to_datetime(demand["time_bucket"])
    demand["energy_kwh"] = pd.to_numeric(demand["energy_kwh"], errors="coerce").fillna(0.0)
    demand["energy_kwh"] = demand["energy_kwh"].clip(lower=0.0)
    demand["session_count"] = pd.to_numeric(demand["session_count"], errors="coerce").fillna(0.0).clip(lower=0.0)
    demand["duration_seconds"] = pd.to_numeric(demand["duration_seconds"], errors="coerce").fillna(0.0).clip(lower=0.0)

    selected_clients = demand["client_id"].value_counts().head(top_clients).index
    demand = demand[demand["client_id"].isin(selected_clients)].copy()

    start = demand["time_bucket"].min().floor("h")
    end = demand["time_bucket"].max().ceil("h")
    full_index = pd.MultiIndex.from_product(
        [selected_clients, pd.date_range(start, end, freq="h")],
        names=["client_id", "time_bucket"],
    )

    site_names = demand.groupby("client_id")["site_name"].first()
    demand = (
        demand.groupby(["client_id", "time_bucket"], as_index=True)[["energy_kwh", "session_count", "duration_seconds"]]
        .sum()
        .reindex(full_index, fill_value=0.0)
        .reset_index()
    )
    demand["site_name"] = demand["client_id"].map(site_names).fillna("")

    parts = []
    for client_id, group in demand.groupby("client_id", sort=False):
        group = group.sort_values("time_bucket").copy()
        group["target_energy_kwh"] = group["energy_kwh"].shift(-1)
        group["active"] = (group["energy_kwh"] > 0).astype(np.float32)
        group["lag_1h"] = group["energy_kwh"].shift(1)
        group["lag_24h"] = group["energy_kwh"].shift(24)
        group["lag_168h"] = group["energy_kwh"].shift(168)
        group["session_count_lag_1h"] = group["session_count"].shift(1)
        group["session_count_lag_24h"] = group["session_count"].shift(24)
        group["session_count_lag_168h"] = group["session_count"].shift(168)
        group["active_lag_1h"] = group["active"].shift(1)
        group["active_lag_24h"] = group["active"].shift(24)
        group["active_lag_168h"] = group["active"].shift(168)
        group["rolling_24h_mean"] = group["energy_kwh"].shift(1).rolling(24).mean()
        group["rolling_168h_mean"] = group["energy_kwh"].shift(1).rolling(168).mean()
        group["rolling_24h_max"] = group["energy_kwh"].shift(1).rolling(24).max()
        group["rolling_168h_max"] = group["energy_kwh"].shift(1).rolling(168).max()
        group["rolling_24h_active_rate"] = group["active"].shift(1).rolling(24).mean()
        group["rolling_168h_active_rate"] = group["active"].shift(1).rolling(168).mean()
        last_active_time = group["time_bucket"].where(group["active"] > 0).ffill().shift(1)
        group["hours_since_last_active"] = (
            (group["time_bucket"] - last_active_time).dt.total_seconds() / 3600.0
        ).clip(upper=720)
        group["trend_1h_vs_24h"] = group["lag_1h"] - group["lag_24h"]
        parts.append(group)

    data = pd.concat(parts, ignore_index=True).dropna()
    hour = data["time_bucket"].dt.hour
    dow = data["time_bucket"].dt.dayofweek
    month = data["time_bucket"].dt.month
    data["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    data["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    data["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    data["dow_cos"] = np.cos(2 * np.pi * dow / 7)
    data["month_sin"] = np.sin(2 * np.pi * month / 12)
    data["month_cos"] = np.cos(2 * np.pi * month / 12)
    data = add_calendar_features(data)
    data = add_site_context(data, selected_clients)

    output_path.parent.mkdir(exist_ok=True)
    data.to_csv(output_path, index=False)
    print(f"Wrote {len(data):,} rows for {top_clients} clients to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=PROCESSED_DIR / "station_demand_hourly.csv")
    parser.add_argument("--output", type=Path, default=PROCESSED_DIR / "supervised_top50_hourly.csv")
    parser.add_argument("--top-clients", type=int, default=50)
    args = parser.parse_args()
    build_dataset(args.input, args.output, args.top_clients)


if __name__ == "__main__":
    main()
