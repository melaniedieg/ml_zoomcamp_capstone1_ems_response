"""Rebuild the borough-hour EMS forecasting dataset from NYC Open Data extracts.

Run after download_data.py (or against the notebook's existing Parquet files):
    python prepare_data.py --data-dir data

Forecast features use information recorded strictly before the start of an hour.
The target is the mean total response time of eligible incidents created during
that hour. Incident counts are labels/weights, never predictors.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


TIMEZONE = "America/New_York"
STUDY_START = "2023-01-01"
STUDY_END = "2025-01-01"
EXCLUDED_DATES = pd.to_datetime([
    "2023-01-01",  # incomplete initial 24-hour response history
    "2023-11-05", "2023-11-06",  # ambiguous fall-back hour and lookback
    "2024-11-03", "2024-11-04",
])
CATEGORICAL_FEATURES = ["borough", "hour", "day_of_week", "month"]
META_COLUMNS = [
    "forecast_utc", "forecast_local", "target_response_seconds", "target_incidents"
]
RAW_COLUMNS = [
    "incident_id", "incident_datetime", "initial_call_type",
    "initial_severity_level_code", "first_assignment_datetime",
    "first_on_scene_datetime", "valid_incident_rspns_time_indc",
    "incident_response_seconds_qy", "borough", "standby_indicator",
    "special_event_indicator", "transfer_indicator",
]
LIFECYCLE_MAPPING = {
    "first_to_hosp_datetime": "departed_scene_utc",
    "first_hosp_arrival_datetime": "hospital_arrival_utc",
    "incident_close_datetime": "closed_utc",
}


def local_to_utc(series: pd.Series) -> pd.Series:
    """Convert NYC wall-clock timestamps to timezone-naive UTC timestamps."""
    return (
        series.dt.tz_localize(TIMEZONE, ambiguous="NaT", nonexistent="NaT")
        .dt.tz_convert("UTC")
        .dt.tz_localize(None)
    )


def period_labels() -> list[str]:
    return ["2022_12_31"] + [
        p.strftime("%Y_%m") for p in pd.period_range("2023-01", "2024-12", freq="M")
    ]


def load_histories(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read one month at a time; return eligible labels and operational history."""
    target_batches = []
    operational_batches = []

    for label in period_labels():
        raw_path = data_dir / "raw" / f"ems_{label}.parquet"
        lifecycle_path = data_dir / "lifecycle" / f"lifecycle_{label}.parquet"
        if not raw_path.is_file() or not lifecycle_path.is_file():
            raise FileNotFoundError(f"Missing source files for {label}; run download_data.py")

        raw = pd.read_parquet(raw_path, columns=RAW_COLUMNS)
        if not raw["incident_id"].is_unique:
            raise ValueError(f"Duplicate incident IDs in {raw_path}")

        local = pd.to_datetime(raw["incident_datetime"])
        created_utc = local_to_utc(local)
        priority = raw["initial_severity_level_code"]

        # The label cohort is narrower than the population contributing demand.
        target_mask = (
            (local >= STUDY_START) & (local < STUDY_END)
            & priority.isin([1, 2, 3])
            & (raw["valid_incident_rspns_time_indc"] == "Y")
            & (raw["incident_response_seconds_qy"] > 0)
            & (raw["standby_indicator"] == "N")
            & (raw["special_event_indicator"] == "N")
            & (raw["transfer_indicator"] == "N")
            & created_utc.notna()
        )
        # Consistent with the notebook's original DST label exclusions.
        for date in ["2023-11-05", "2024-11-03"]:
            target_mask &= ~local.between(
                f"{date} 02:00:00", f"{date} 03:00:00", inclusive="left"
            )

        targets = raw.loc[target_mask, [
            "incident_id", "borough", "incident_response_seconds_qy"
        ]].copy()
        targets["forecast_utc"] = created_utc.loc[target_mask].dt.floor("h")
        target_batches.append(targets)

        demand_mask = (
            priority.between(1, 7)
            & (raw["initial_call_type"] != "STNDBY")
            & created_utc.notna()
        )
        op = raw.loc[demand_mask, [
            "incident_id", "borough", "initial_severity_level_code"
        ]].copy()
        op["created_utc"] = created_utc.loc[demand_mask]

        for raw_col, utc_col in [
            ("first_assignment_datetime", "assigned_utc"),
            ("first_on_scene_datetime", "arrived_utc"),
        ]:
            op[utc_col] = local_to_utc(pd.to_datetime(
                raw.loc[demand_mask, raw_col], errors="coerce"
            ))
            op.loc[op[utc_col] < op["created_utc"], utc_col] = pd.NaT

        lifecycle = pd.read_parquet(lifecycle_path).set_index(
            "incident_id", verify_integrity=True
        )
        if not op["incident_id"].isin(lifecycle.index).all():
            raise ValueError(f"Lifecycle records do not match raw incident IDs for {label}")

        for raw_col, utc_col in LIFECYCLE_MAPPING.items():
            op[utc_col] = local_to_utc(pd.to_datetime(
                op["incident_id"].map(lifecycle[raw_col]), errors="coerce"
            ))

        operational_batches.append(op)
        print(f"Loaded {label}: {len(raw):,} raw, {len(targets):,} eligible labels", flush=True)

    targets = pd.concat(target_batches, ignore_index=True)
    operational = pd.concat(operational_batches, ignore_index=True)
    if not targets["incident_id"].is_unique or not operational["incident_id"].is_unique:
        raise ValueError("Duplicate incident IDs across source periods")
    return targets, operational


def count_prior_incidents(history: pd.Series, events: pd.Series, minutes: int) -> np.ndarray:
    """Count records with timestamps in [t-window, t)."""
    times = np.sort(history.to_numpy(dtype="datetime64[ns]"))
    t = events.to_numpy(dtype="datetime64[ns]")
    left = np.searchsorted(times, t - np.timedelta64(minutes, "m"), side="left")
    right = np.searchsorted(times, t, side="left")
    return (right - left).astype("int32")


def count_active_intervals(starts: pd.Series, ends: pd.Series, events: pd.Series) -> np.ndarray:
    """Count intervals started, but not ended, strictly before each forecast time."""
    start_times = np.sort(starts.to_numpy(dtype="datetime64[ns]"))
    end_times = np.sort(ends.to_numpy(dtype="datetime64[ns]"))
    t = events.to_numpy(dtype="datetime64[ns]")
    return (
        np.searchsorted(start_times, t, side="left")
        - np.searchsorted(end_times, t, side="left")
    ).astype("int32")


def rolling_response_mean(history: pd.DataFrame, events: pd.Series, minutes: int) -> np.ndarray:
    """Average responses whose first arrival was recorded in [t-window, t)."""
    history = history.sort_values("arrived_utc")
    times = history["arrived_utc"].to_numpy(dtype="datetime64[ns]")
    values = history["observed_response_seconds"].to_numpy(dtype="float64")
    cumulative = np.concatenate([[0.0], np.cumsum(values)])
    t = events.to_numpy(dtype="datetime64[ns]")
    left = np.searchsorted(times, t - np.timedelta64(minutes, "m"), side="left")
    right = np.searchsorted(times, t, side="left")
    counts = right - left
    return np.divide(
        cumulative[right] - cumulative[left], counts,
        out=np.full(len(t), np.nan), where=counts > 0,
    )


def prepare_operational_intervals(op: pd.DataFrame) -> pd.DataFrame:
    """Reconstruct capped response/lifecycle stages; these are incident proxies."""
    created = op["created_utc"]
    cap_60m = created + pd.Timedelta(minutes=60)
    op["scene_end"] = op["arrived_utc"].where(op["arrived_utc"] <= cap_60m, cap_60m)
    op["assignment_end"] = op["assigned_utc"].where(
        op["assigned_utc"] <= op["scene_end"], op["scene_end"]
    )

    cap_6h = created + pd.Timedelta(hours=6)
    op["lifecycle_end"] = op["closed_utc"].where(
        (op["closed_utc"] >= created) & (op["closed_utc"] <= cap_6h), cap_6h
    )

    def bounded_milestone(timestamp: pd.Series, next_stage: pd.Series) -> pd.Series:
        valid = timestamp.notna() & (timestamp >= created) & (timestamp <= next_stage)
        return timestamp.where(valid, next_stage)

    for output, source, later in [
        ("hospital_start", "hospital_arrival_utc", "lifecycle_end"),
        ("transport_start", "departed_scene_utc", "hospital_start"),
        ("scene_start", "arrived_utc", "transport_start"),
        ("assignment_start", "assigned_utc", "scene_start"),
    ]:
        op[output] = bounded_milestone(op[source], op[later])

    op["observed_response_seconds"] = (op["arrived_utc"] - created).dt.total_seconds()
    return op.loc[
        op["initial_severity_level_code"].isin([1, 2, 3])
        & (op["observed_response_seconds"] > 0),
        ["borough", "arrived_utc", "observed_response_seconds"],
    ].copy()


def add_hourly_features(frame, mask, prefix, history, completed):
    """Add the 9 original demand, workload and recent-performance predictors."""
    events = frame.loc[mask, "forecast_utc"]
    for minutes in [15, 30, 60]:
        frame.loc[mask, f"{prefix}_demand_{minutes}m"] = count_prior_incidents(
            history["created_utc"], events, minutes
        )
    high_priority = history.loc[history["initial_severity_level_code"].isin([1, 2, 3])]
    frame.loc[mask, f"{prefix}_high_priority_demand_60m"] = count_prior_incidents(
        high_priority["created_utc"], events, 60
    )
    unassigned = count_active_intervals(history["created_utc"], history["assignment_end"], events)
    awaiting_scene = count_active_intervals(history["created_utc"], history["scene_end"], events)
    frame.loc[mask, f"{prefix}_awaiting_assignment_60m"] = unassigned
    frame.loc[mask, f"{prefix}_assigned_awaiting_scene_60m"] = awaiting_scene - unassigned
    for minutes, label in [(60, "60m"), (1440, "24h")]:
        frame.loc[mask, f"{prefix}_recent_response_{label}"] = rolling_response_mean(
            completed, events, minutes
        )
    frame.loc[mask, f"{prefix}_recent_response_n_60m"] = count_prior_incidents(
        completed["arrived_utc"], events, 60
    )


def add_lifecycle_features(frame, mask, prefix, history):
    """Add five mutually exclusive six-hour incident-stage counts."""
    events = frame.loc[mask, "forecast_utc"]
    end = history["lifecycle_end"]
    counts = [count_active_intervals(history[col], end, events) for col in [
        "created_utc", "assignment_start", "scene_start", "transport_start", "hospital_start"
    ]]
    stages = {
        "awaiting_assignment_6h": counts[0] - counts[1],
        "awaiting_scene_6h": counts[1] - counts[2],
        "on_scene_6h": counts[2] - counts[3],
        "transport_6h": counts[3] - counts[4],
        "hospital_to_close_6h": counts[4],
    }
    if any((values < 0).any() for values in stages.values()):
        raise ValueError("Negative operational stage count")
    if not np.array_equal(sum(stages.values()), counts[0]):
        raise ValueError("Lifecycle stages do not reconcile to total open incidents")
    for name, values in stages.items():
        frame.loc[mask, f"{prefix}_{name}"] = values


def build_features(data_dir: Path) -> pd.DataFrame:
    targets, operational = load_histories(data_dir)
    completed = prepare_operational_intervals(operational)

    hourly_targets = targets.groupby(["borough", "forecast_utc"]).agg(
        target_response_seconds=("incident_response_seconds_qy", "mean"),
        target_incidents=("incident_id", "size"),
    ).reset_index()
    boroughs = sorted(targets["borough"].unique())
    start = pd.Timestamp(STUDY_START, tz=TIMEZONE).tz_convert("UTC").tz_localize(None)
    end = pd.Timestamp(STUDY_END, tz=TIMEZONE).tz_convert("UTC").tz_localize(None)
    hours = pd.date_range(start, end, freq="h", inclusive="left")
    hourly = pd.MultiIndex.from_product(
        [boroughs, hours], names=["borough", "forecast_utc"]
    ).to_frame(index=False).merge(hourly_targets, on=["borough", "forecast_utc"], how="left")
    hourly["target_incidents"] = hourly["target_incidents"].fillna(0).astype(int)
    hourly["forecast_local"] = (
        hourly["forecast_utc"].dt.tz_localize("UTC")
        .dt.tz_convert(TIMEZONE).dt.tz_localize(None)
    )

    # The full grid precedes target-based filtering; all features are evaluated
    # at the forecast instant and never use the following hour's labels.
    add_hourly_features(hourly, np.ones(len(hourly), dtype=bool), "city", operational, completed)
    for borough in boroughs:
        print(f"Building hourly features: {borough}", flush=True)
        add_hourly_features(
            hourly, hourly["borough"] == borough, "borough",
            operational.loc[operational["borough"] == borough],
            completed.loc[completed["borough"] == borough],
        )
    for window in ["60m", "24h"]:
        hourly[f"borough_recent_response_{window}"] = (
            hourly[f"borough_recent_response_{window}"]
            .fillna(hourly[f"city_recent_response_{window}"])
        )

    hourly["hour"] = hourly["forecast_local"].dt.hour
    hourly["day_of_week"] = hourly["forecast_local"].dt.dayofweek
    hourly["month"] = hourly["forecast_local"].dt.month

    hourly = hourly.loc[
        hourly["target_response_seconds"].notna()
        & ~hourly["forecast_local"].dt.normalize().isin(EXCLUDED_DATES)
    ].copy()

    add_lifecycle_features(hourly, np.ones(len(hourly), dtype=bool), "city", operational)
    for borough in boroughs:
        print(f"Building lifecycle features: {borough}", flush=True)
        add_lifecycle_features(
            hourly, hourly["borough"] == borough, "borough",
            operational.loc[operational["borough"] == borough],
        )

    numerical = [col for col in hourly.columns if col.startswith(("city_", "borough_"))]
    hourly[CATEGORICAL_FEATURES] = hourly[CATEGORICAL_FEATURES].astype(str)
    result = hourly[META_COLUMNS + CATEGORICAL_FEATURES + numerical].reset_index(drop=True)
    if result.duplicated(["borough", "forecast_utc"]).any():
        raise ValueError("Duplicate borough-hour forecasts")
    if result["borough_recent_response_24h"].isna().any():
        raise ValueError("Missing residual-forecast baseline")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    output = args.output or args.data_dir / "processed" / "hourly_features.parquet"
    output.parent.mkdir(parents=True, exist_ok=True)
    result = build_features(args.data_dir)
    result.to_parquet(output, index=False)
    print(f"Saved {len(result):,} rows and {len(result.columns) - len(META_COLUMNS)} predictors to {output}")


if __name__ == "__main__":
    main()
