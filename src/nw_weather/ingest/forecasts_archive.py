"""Fetch lead-time-aligned historical multi-model forecasts via Open-Meteo Previous Runs API.

Preserves true forecast lead times (Day 1 through Day 7) across multiple global weather models
(ECMWF IFS, NOAA GFS, DWD ICON, CMC GEM) so ML training reflects genuine forecast error decay.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import logging
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from nw_weather.config import DATA_DIR, ensure_dirs, load_models_config, load_stations
from nw_weather.ingest.http_utils import get_json

logger = logging.getLogger(__name__)

BASE_VARS = [
    "temperature_2m",
    "precipitation",
    "wind_speed_10m",
    "pressure_msl",
]

SHORT_NAME = {
    "temperature_2m": "t2m",
    "precipitation": "precip_3h",
    "wind_speed_10m": "ws10m",
    "pressure_msl": "mslp",
}


def _date_chunks(start_date: str, end_date: str, chunk_days: int = 120) -> list[tuple[str, str]]:
    s = datetime.strptime(start_date, "%Y-%m-%d").date()
    e = datetime.strptime(end_date, "%Y-%m-%d").date()
    chunks = []
    cur = s
    while cur <= e:
        nxt = min(cur + timedelta(days=chunk_days - 1), e)
        chunks.append((cur.strftime("%Y-%m-%d"), nxt.strftime("%Y-%m-%d")))
        cur = nxt + timedelta(days=1)
    return chunks


def _parse_prev_runs_item(
    item: dict,
    station_id: str,
    model_key: str,
    prev_days: list[int],
) -> pd.DataFrame:
    hourly = item["hourly"]
    times = pd.to_datetime(hourly["time"], utc=True)
    model_elev = float(item.get("elevation", np.nan))
    mask_3h = times.hour % 3 == 0

    frames = []
    for k in prev_days:
        suffix = "" if k == 0 else f"_previous_day{k}"
        cols: dict[str, pd.Series | np.ndarray] = {}
        has_any = False
        for var in BASE_VARS:
            col_key = f"{var}{suffix}"
            if col_key not in hourly:
                continue
            vals = pd.to_numeric(pd.Series(hourly[col_key]), errors="coerce")
            if var == "precipitation":
                vals = vals.rolling(window=3, min_periods=1).sum()
            if vals.notna().any():
                has_any = True
            cols[SHORT_NAME[var]] = vals.to_numpy()[mask_3h]

        if not has_any:
            continue

        valid_3h = times[mask_3h]
        # previous_day k corresponds to a forecast run initialized k days earlier at 00:00 UTC
        init_utc = valid_3h.floor("D") - pd.Timedelta(days=k)
        lead_hours = ((valid_3h - init_utc).total_seconds() // 3600).astype(np.int32)
        # Keep lead_hours strictly in 3..168 (for 00:00 UTC on k=0, lead=0 is analysis; skip or keep >=3)
        df_k = pd.DataFrame(cols)
        df_k["station_id"] = station_id
        df_k["model"] = model_key
        df_k["init_time_utc"] = init_utc
        df_k["valid_time_utc"] = valid_3h
        df_k["lead_hours"] = lead_hours
        df_k["lead_day"] = k + 1
        df_k["model_elev_m"] = model_elev
        df_k = df_k[(df_k["lead_hours"] >= 3) & (df_k["lead_hours"] <= 168)]
        frames.append(df_k)

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def fetch_historical_forecasts(
    start_date: str = "2026-09-01",
    end_date: str | None = None,
    models: list[str] | None = None,
    batch_size: int = 5,
    max_workers: int = 1,
    force: bool = False,
) -> dict[str, pd.DataFrame]:
    """Fetch archived multi-lead forecasts per model and persist to Parquet."""
    ensure_dirs()
    cfg = load_models_config()
    stations = load_stations()
    url = cfg["endpoints"]["open_meteo_previous_runs"]
    prev_days = [0, 1, 2, 3, 4, 5, 6]

    if end_date is None:
        end_date = (datetime.now(timezone.utc) - timedelta(days=1)).strftime("%Y-%m-%d")

    if models is None:
        models = [k for k, v in cfg["models"].items() if v.get("supports_previous_runs", False)]

    hourly_fields = []
    for k in prev_days:
        suffix = "" if k == 0 else f"_previous_day{k}"
        for v in BASE_VARS:
            hourly_fields.append(f"{v}{suffix}")
    hourly_str = ",".join(hourly_fields)

    chunks = _date_chunks(start_date, end_date, chunk_days=190)
    results: dict[str, pd.DataFrame] = {}

    def _fetch_one_batch(model_key: str, om_model: str, c_start: str, c_end: str, batch: list) -> list[pd.DataFrame]:
        params = {
            "latitude": ",".join(str(s.lat) for s in batch),
            "longitude": ",".join(str(s.lon) for s in batch),
            "start_date": c_start,
            "end_date": c_end,
            "hourly": hourly_str,
            "models": om_model,
            "wind_speed_unit": "ms",
            "timezone": "UTC",
        }
        payload = get_json(url, params=params, timeout=90.0)
        time.sleep(1.2)
        items = payload if isinstance(payload, list) else [payload]
        out_frames: list[pd.DataFrame] = []
        for st, item in zip(batch, items):
            parsed = _parse_prev_runs_item(item, st.station_id, model_key, prev_days)
            if not parsed.empty:
                out_frames.append(parsed)
        return out_frames

    for model_key in models:
        out_path = DATA_DIR / "raw_forecasts" / f"archive_{model_key}.parquet"
        if out_path.exists() and not force:
            logger.info("Loading existing archived forecasts for %s from %s", model_key, out_path)
            results[model_key] = pd.read_parquet(out_path)
            continue

        om_model = cfg["models"][model_key]["open_meteo_id"]
        parts: list[pd.DataFrame] = []
        jobs = [
            (c_start, c_end, stations[i : i + batch_size])
            for c_start, c_end in chunks
            for i in range(0, len(stations), batch_size)
        ]
        logger.info("[%s] Fetching %d batches (%s..%s) with %d workers...", model_key, len(jobs), start_date, end_date, max_workers)

        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = {}
            for idx, (c_start, c_end, batch) in enumerate(jobs):
                fut = ex.submit(_fetch_one_batch, model_key, om_model, c_start, c_end, batch)
                futs[fut] = (idx + 1, c_start, c_end)
                time.sleep(0.6)
            for fut in as_completed(futs):
                b_num, c_start, c_end = futs[fut]
                try:
                    frames = fut.result()
                    parts.extend(frames)
                    logger.info("[%s] Batch %d/%d done (%d frames)", model_key, b_num, len(jobs), len(frames))
                except Exception as exc:
                    logger.warning("[%s] Batch %d/%d (%s..%s) failed: %s", model_key, b_num, len(jobs), c_start, c_end, exc)

        if parts:
            df_model = pd.concat(parts, ignore_index=True)
            df_model = df_model.drop_duplicates(subset=["station_id", "init_time_utc", "lead_hours"])
            df_model = df_model.sort_values(["station_id", "init_time_utc", "lead_hours"]).reset_index(drop=True)
            df_model.to_parquet(out_path, index=False)
            logger.info("Saved %s archive (%d rows) to %s", model_key, len(df_model), out_path)
            results[model_key] = df_model
        else:
            logger.warning("No archive rows returned for model %s", model_key)

    return results


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    res = fetch_historical_forecasts()
    for k, df in res.items():
        print(f"{k}: {len(df)} rows, valid {df['valid_time_utc'].min()} .. {df['valid_time_utc'].max()}")
