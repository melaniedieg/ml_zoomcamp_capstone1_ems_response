"""Download the study period from the public NYC EMS Incident Dispatch API.

    python download_data.py --data-dir data

The two extracts mirror the original notebook's cached Parquet files. The
download is resumable, reads pages of 20,000 records, retries transient server
errors, and writes complete files atomically.
"""

from __future__ import annotations

import argparse
from io import StringIO
from pathlib import Path

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


URL = "https://data.cityofnewyork.us/resource/76xm-jjuj.csv"
RAW_COLUMNS = [
    "incident_id", "incident_datetime", "initial_call_type",
    "initial_severity_level_code", "first_assignment_datetime",
    "first_on_scene_datetime", "valid_incident_rspns_time_indc",
    "incident_response_seconds_qy", "dispatch_response_seconds_qy",
    "incident_travel_tm_seconds_qy", "borough", "incident_dispatch_area",
    "zipcode", "communitydistrict", "held_indicator", "standby_indicator",
    "special_event_indicator", "transfer_indicator", "reopen_indicator",
]
LIFECYCLE_COLUMNS = [
    "incident_id", "first_to_hosp_datetime", "first_hosp_arrival_datetime",
    "incident_close_datetime",
]


def make_session() -> requests.Session:
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=Retry(
        total=5, backoff_factor=2,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"], respect_retry_after_header=True,
    )))
    return session


def periods():
    yield "2022-12-31", "2023-01-01", "2022_12_31"
    months = pd.date_range("2023-01-01", "2025-01-01", freq="MS")
    for start, end in zip(months[:-1], months[1:]):
        yield start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d"), start.strftime("%Y_%m")


def download_period(session, start, end, columns, page_size=20000):
    frames = []
    offset = 0
    while True:
        response = session.get(URL, params={
            "$select": ",".join(columns),
            "$where": (
                f"incident_datetime >= '{start}T00:00:00' "
                f"AND incident_datetime < '{end}T00:00:00'"
            ),
            "$order": "incident_datetime, incident_id",
            "$limit": page_size,
            "$offset": offset,
        }, timeout=180)
        response.raise_for_status()
        try:
            page = pd.read_csv(StringIO(response.text))
        except pd.errors.EmptyDataError:
            break
        if page.empty:
            break
        if not set(columns).issubset(page.columns):
            raise ValueError("Unexpected response columns from NYC Open Data")
        frames.append(page[columns])
        offset += len(page)
        if len(page) < page_size:
            break
    result = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=columns)
    if not result["incident_id"].is_unique:
        raise ValueError(f"Duplicate incidents in {start} to {end}")
    return result


def resilient_download(session, start, end, columns, page_size):
    try:
        return download_period(session, start, end, columns, page_size)
    except requests.RequestException as error:
        # A large date query sometimes fails even after retries. Split it into
        # weekly queries, but propagate permanent client errors instead.
        status = getattr(getattr(error, "response", None), "status_code", None)
        if status is not None and status < 500 and status != 429:
            raise
        dates = list(pd.date_range(start, end, freq="7D"))
        if dates[-1] != pd.Timestamp(end):
            dates.append(pd.Timestamp(end))
        if len(dates) <= 2:
            raise
        print(f"Retrying {start} to {end} in weekly batches", flush=True)
        frames = [download_period(
            session, a.strftime("%Y-%m-%d"), b.strftime("%Y-%m-%d"), columns, page_size
        ) for a, b in zip(dates[:-1], dates[1:])]
        result = pd.concat(frames, ignore_index=True)
        if not result["incident_id"].is_unique:
            raise ValueError(f"Duplicate incidents in weekly batches for {start}")
        return result


def save_atomic(frame: pd.DataFrame, path: Path):
    tmp = path.with_suffix(".tmp.parquet")
    frame.to_parquet(tmp, index=False)
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--page-size", type=int, default=20000)
    args = parser.parse_args()
    raw_dir = args.data_dir / "raw"
    lifecycle_dir = args.data_dir / "lifecycle"
    raw_dir.mkdir(parents=True, exist_ok=True)
    lifecycle_dir.mkdir(parents=True, exist_ok=True)

    with make_session() as session:
        for start, end, label in periods():
            raw_path = raw_dir / f"ems_{label}.parquet"
            life_path = lifecycle_dir / f"lifecycle_{label}.parquet"
            if raw_path.exists() and life_path.exists():
                print(f"Skipping {label}: both extracts already exist", flush=True)
                continue

            # Fetch both column sets together if neither file exists. If one
            # was previously saved, only download the missing column set.
            columns = list(dict.fromkeys(
                ([] if raw_path.exists() else RAW_COLUMNS)
                + ([] if life_path.exists() else LIFECYCLE_COLUMNS)
            ))
            batch = resilient_download(session, start, end, columns, args.page_size)
            if batch.empty:
                raise ValueError(f"No incidents returned for {label}")
            if not raw_path.exists():
                save_atomic(batch[RAW_COLUMNS], raw_path)
            if not life_path.exists():
                save_atomic(batch[LIFECYCLE_COLUMNS], life_path)
            print(f"Saved {label}: {len(batch):,} incidents", flush=True)


if __name__ == "__main__":
    main()
