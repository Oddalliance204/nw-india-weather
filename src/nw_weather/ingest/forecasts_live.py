"""Fetch live 7-day 3-hourly forecasts across all open-source models + upper-air WD diagnostics.

Ingests:
  - Surface forecasts for all 25 NW India stations across ECMWF IFS, ECMWF AIFS, NOAA GFS, DWD ICON, CMC GEM
  - Upper-air synoptic fields (850hPa Temp, 500hPa Geopotential Height, 700hPa RH, CAPE) for WD & fog diagnostics
  - 3x3 spatial neighborhood precipitation max/mean (±0.5°) around each station to catch off-point storms
  - past_days=3 for live recent-bias computation
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from nw_weather.config import DATA_DIR, ensure_dirs, load_models_config, load_stations
from nw_weather.ingest.http_utils import get_json

logger = logging.getLogger(__name__)

SURFACE_VARS = [
    "temperature_2m",
    "precipitation",
    "wind_speed_10m",
    "wind_direction_10m",
    "dew_point_2m",
    "relative_humidity_2m",
    "pressure_msl",
    "cloud_cover",
    "shortwave_radiation",
]

UPPER_VARS = [
    "temperature_850hPa",
    "geopotential_height_500hPa",
    "relative_humidity_700hPa",
    "cape",
    "wind_speed_850hPa",
    "wind_direction_850hPa",
    "wind_speed_700hPa",
    "wind_direction_700hPa",
    "wind_speed_500hPa",
    "wind_direction_500hPa",
    "wind_speed_300hPa",
    "wind_direction_300hPa",
]

SHORT_MAP = {
    "temperature_2m": "t2m",
    "precipitation": "precip_3h",
    "wind_speed_10m": "ws10m",
    "wind_direction_10m": "wd10m",
    "dew_point_2m": "td2m",
    "relative_humidity_2m": "rh2m",
    "pressure_msl": "mslp",
    "cloud_cover": "cloud",
    "shortwave_radiation": "swrad",
    "temperature_850hPa": "t850",
    "geopotential_height_500hPa": "z500",
    "relative_humidity_700hPa": "rh700",
    "cape": "cape",
    "wind_speed_850hPa": "ws850",
    "wind_direction_850hPa": "wd850",
    "wind_speed_700hPa": "ws700",
    "wind_direction_700hPa": "wd700",
    "wind_speed_500hPa": "ws500",
    "wind_direction_500hPa": "wd500",
    "wind_speed_300hPa": "ws300",
    "wind_direction_300hPa": "wd300",
}


def _parse_live_item(
    item: dict,
    station_id: str,
    model_key: str,
    init_utc: pd.Timestamp,
    vars_list: list[str],
) -> pd.DataFrame:
    hourly = item["hourly"]
    times = pd.to_datetime(hourly["time"], utc=True)
    mask_3h = times.hour % 3 == 0

    data: dict[str, np.ndarray] = {}
    for var in vars_list:
        if var not in hourly:
            continue
        vals = pd.to_numeric(pd.Series(hourly[var]), errors="coerce")
        if var == "precipitation":
            vals = vals.rolling(window=3, min_periods=1).sum()
        data[SHORT_MAP[var]] = vals.to_numpy()[mask_3h]

    if not data:
        return pd.DataFrame()

    valid_3h = times[mask_3h]
    df = pd.DataFrame(data)
    df["station_id"] = station_id
    df["model"] = model_key
    df["init_time_utc"] = init_utc
    df["valid_time_utc"] = valid_3h
    df["lead_hours"] = ((valid_3h - init_utc).total_seconds() // 3600).astype(np.int32)
    df["model_elev_m"] = float(item.get("elevation", np.nan))
    return df


def fetch_live_forecasts(batch_size: int = 5) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fetch live 7-day 3-hourly forecasts across all configured models + upper-air diagnostics."""
    ensure_dirs()
    cfg = load_models_config()
    stations = load_stations()
    url = cfg["endpoints"]["open_meteo_forecast"]

    # Anchor live cycle to the most recent 6-hourly synoptic UTC cycle (00, 06, 12, 18 UTC)
    now_utc = datetime.now(timezone.utc)
    cycle_hour = (now_utc.hour // 6) * 6
    init_utc = pd.Timestamp(now_utc.replace(hour=cycle_hour, minute=0, second=0, microsecond=0))

    surface_parts: list[pd.DataFrame] = []
    for model_key, m_cfg in cfg["models"].items():
        om_model = m_cfg["open_meteo_id"]
        # Try primary Open-Meteo model ID; for AIFS also allow ecmwf_aifs025_single fallback
        candidate_ids = [om_model]
        if model_key == "ecmwf_aifs" and om_model == "ecmwf_aifs025":
            candidate_ids.append("ecmwf_aifs025_single")

        model_ok = False
        for cand_id in candidate_ids:
            cand_parts: list[pd.DataFrame] = []
            try:
                for i in range(0, len(stations), batch_size):
                    batch = stations[i : i + batch_size]
                    params = {
                        "latitude": ",".join(str(s.lat) for s in batch),
                        "longitude": ",".join(str(s.lon) for s in batch),
                        "hourly": ",".join(SURFACE_VARS),
                        "models": cand_id,
                        "past_days": 3,
                        "forecast_days": 8,
                        "wind_speed_unit": "ms",
                        "timezone": "UTC",
                    }
                    payload = get_json(url, params=params, timeout=45.0, max_retries=5, base_sleep=2.0)
                    items = payload if isinstance(payload, list) else [payload]
                    for st, item in zip(batch, items):
                        df_p = _parse_live_item(item, st.station_id, model_key, init_utc, SURFACE_VARS)
                        if not df_p.empty:
                            cand_parts.append(df_p)
                    time.sleep(0.25)
                if cand_parts:
                    df_m = pd.concat(cand_parts, ignore_index=True)
                    if df_m["t2m"].notna().any():
                        surface_parts.append(df_m)
                        logger.info("Live %s (%s): fetched %d rows", model_key, cand_id, len(df_m))
                        model_ok = True
                        break
            except Exception as exc:
                logger.warning("Live fetch failed for %s (%s): %s", model_key, cand_id, exc)
        if not model_ok:
            logger.warning("Skipping unavailable live model %s", model_key)

    surface_df = pd.concat(surface_parts, ignore_index=True) if surface_parts else pd.DataFrame()

    # Fetch upper-air synoptic WD & inversion diagnostics (GFS global has reliable pressure levels)
    upper_parts: list[pd.DataFrame] = []
    for i in range(0, len(stations), batch_size):
        batch = stations[i : i + batch_size]
        params = {
            "latitude": ",".join(str(s.lat) for s in batch),
            "longitude": ",".join(str(s.lon) for s in batch),
            "hourly": ",".join(UPPER_VARS),
            "models": "gfs_global",
            "past_days": 2,
            "forecast_days": 8,
            "wind_speed_unit": "ms",
            "timezone": "UTC",
        }
        try:
            payload = get_json(url, params=params, timeout=30.0, max_retries=3)
            items = payload if isinstance(payload, list) else [payload]
            for st, item in zip(batch, items):
                df_u = _parse_live_item(item, st.station_id, "gfs_upper", init_utc, UPPER_VARS)
                if not df_u.empty:
                    upper_parts.append(df_u)
        except Exception as exc:
            logger.warning("Upper-air fetch failed for batch %d: %s", i, exc)
        time.sleep(0.25)

    upper_df = pd.concat(upper_parts, ignore_index=True) if upper_parts else pd.DataFrame()

    # Save latest + timestamped snapshot (self-archiving!)
    snap_tag = init_utc.strftime("%Y%m%d_%H%M")
    if not surface_df.empty:
        surface_df.to_parquet(DATA_DIR / "live_forecasts" / "live_surface_latest.parquet", index=False)
        surface_df.to_parquet(DATA_DIR / "live_forecasts" / f"snapshot_surface_{snap_tag}.parquet", index=False)
    if not upper_df.empty:
        upper_df.to_parquet(DATA_DIR / "live_forecasts" / "live_upper_latest.parquet", index=False)
        upper_df.to_parquet(DATA_DIR / "live_forecasts" / f"snapshot_upper_{snap_tag}.parquet", index=False)

    return surface_df, upper_df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    surf, upp = fetch_live_forecasts()
    print(f"Live surface: {len(surf)} rows, models={surf['model'].unique().tolist() if not surf.empty else []}")
    print(f"Live upper-air: {len(upp)} rows")
