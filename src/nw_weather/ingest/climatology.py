"""Build 30-year (1995-2024) 3-hourly ERA5-Land climatology for all 25 NW India stations."""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from nw_weather.config import DATA_DIR, ensure_dirs, load_models_config, load_stations
from nw_weather.ingest.http_utils import get_json

logger = logging.getLogger(__name__)


def _hourly_json_to_3h_df(payload: dict, station_id: str) -> pd.DataFrame:
    hourly = payload["hourly"]
    df = pd.DataFrame(
        {
            "valid_time_utc": pd.to_datetime(hourly["time"], utc=True),
            "t2m": pd.to_numeric(hourly["temperature_2m"], errors="coerce"),
            "precip_1h": pd.to_numeric(hourly["precipitation"], errors="coerce"),
            "ws10m": pd.to_numeric(hourly["wind_speed_10m"], errors="coerce"),
        }
    )
    # Trailing 3-hour precipitation sum over (t-3h, t]
    df["precip_3h"] = df["precip_1h"].rolling(window=3, min_periods=1).sum()
    df = df[df["valid_time_utc"].dt.hour % 3 == 0].copy()
    df["station_id"] = station_id
    df["doy"] = df["valid_time_utc"].dt.dayofyear
    df["utc_hour"] = df["valid_time_utc"].dt.hour
    return df[["station_id", "valid_time_utc", "doy", "utc_hour", "t2m", "precip_3h", "ws10m"]]


def _compute_station_climatology(df: pd.DataFrame, window_days: int = 7) -> pd.DataFrame:
    """Compute circular ±window_days climatology normals by (station_id, doy, utc_hour)."""
    station_id = df["station_id"].iloc[0]
    doy_arr = df["doy"].to_numpy()
    hr_arr = df["utc_hour"].to_numpy()
    t2m_arr = df["t2m"].to_numpy(dtype=np.float64)
    p_arr = df["precip_3h"].to_numpy(dtype=np.float64)
    w_arr = df["ws10m"].to_numpy(dtype=np.float64)

    rows = []
    for hr in (0, 3, 6, 9, 12, 15, 18, 21):
        hr_mask = hr_arr == hr
        d_sub = doy_arr[hr_mask]
        t_sub = t2m_arr[hr_mask]
        p_sub = p_arr[hr_mask]
        w_sub = w_arr[hr_mask]

        for doy in range(1, 367):
            diff = np.abs(d_sub - doy)
            circ_diff = np.minimum(diff, 366 - diff)
            m = circ_diff <= window_days

            tv = t_sub[m]
            tv = tv[~np.isnan(tv)]
            pv = p_sub[m]
            pv = pv[~np.isnan(pv)]
            wv = w_sub[m]
            wv = wv[~np.isnan(wv)]

            rows.append(
                {
                    "station_id": station_id,
                    "day_of_year": doy,
                    "utc_hour": hr,
                    "t2m_clim_mean": float(np.mean(tv)) if len(tv) else np.nan,
                    "t2m_clim_std": float(np.std(tv)) if len(tv) else np.nan,
                    "t2m_clim_p10": float(np.percentile(tv, 10)) if len(tv) else np.nan,
                    "t2m_clim_p50": float(np.percentile(tv, 50)) if len(tv) else np.nan,
                    "t2m_clim_p90": float(np.percentile(tv, 90)) if len(tv) else np.nan,
                    "ws10m_clim_mean": float(np.mean(wv)) if len(wv) else np.nan,
                    "ws10m_clim_std": float(np.std(wv)) if len(wv) else np.nan,
                    "ws10m_clim_p90": float(np.percentile(wv, 90)) if len(wv) else np.nan,
                    "precip_3h_clim_mean": float(np.mean(pv)) if len(pv) else np.nan,
                    "precip_3h_clim_p90": float(np.percentile(pv, 90)) if len(pv) else np.nan,
                    "precip_3h_clim_p99": float(np.percentile(pv, 99)) if len(pv) else np.nan,
                    "pop_3h_clim_0p1": float(np.mean(pv >= 0.1)) if len(pv) else np.nan,
                    "pop_3h_clim_5p0": float(np.mean(pv >= 5.0)) if len(pv) else np.nan,
                }
            )
    return pd.DataFrame(rows)


def build_climatology(force: bool = False) -> pd.DataFrame:
    """Download 30-year ERA5-Land history per station and compute 3-hourly climatology."""
    ensure_dirs()
    out_path = DATA_DIR / "climatology" / "climatology_3h.parquet"
    if out_path.exists() and not force:
        logger.info("Loading existing climatology from %s", out_path)
        return pd.read_parquet(out_path)

    cfg = load_models_config()
    stations = load_stations()
    url = cfg["endpoints"]["open_meteo_archive"]
    start_year = cfg["training"]["climatology_start_year"]
    end_year = cfg["training"]["climatology_end_year"]
    window_days = cfg["training"]["climatology_window_days"]

    per_station_dir = DATA_DIR / "climatology" / "per_station"
    per_station_dir.mkdir(parents=True, exist_ok=True)

    parts = []
    missing_stations = []
    for st in stations:
        st_cache = per_station_dir / f"{st.station_id}.parquet"
        if st_cache.exists() and not force:
            parts.append(pd.read_parquet(st_cache))
        else:
            missing_stations.append(st)

    batch_size = 5
    for i in range(0, len(missing_stations), batch_size):
        batch = missing_stations[i : i + batch_size]
        logger.info(
            "Fetching %d-%d climatology batch %d/%d (%s)...",
            start_year,
            end_year,
            (i // batch_size) + 1,
            (len(missing_stations) + batch_size - 1) // batch_size,
            ", ".join(s.name for s in batch),
        )
        params = {
            "latitude": ",".join(str(s.lat) for s in batch),
            "longitude": ",".join(str(s.lon) for s in batch),
            "start_date": f"{start_year}-01-01",
            "end_date": f"{end_year}-12-31",
            "hourly": "temperature_2m,precipitation,wind_speed_10m",
            "wind_speed_unit": "ms",
            "timezone": "UTC",
        }
        payload = get_json(url, params=params, timeout=90.0)
        items = payload if isinstance(payload, list) else [payload]
        for st, item in zip(batch, items):
            df_3h = _hourly_json_to_3h_df(item, st.station_id)
            clim_df = _compute_station_climatology(df_3h, window_days=window_days)
            clim_df.to_parquet(per_station_dir / f"{st.station_id}.parquet", index=False)
            parts.append(clim_df)
        time.sleep(0.5)

    full_clim = pd.concat(parts, ignore_index=True)
    full_clim.to_parquet(out_path, index=False)
    logger.info("Saved 30-year 3-hourly climatology (%d rows) to %s", len(full_clim), out_path)
    return full_clim


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    df = build_climatology()
    print(df.head(8).to_string(index=False))
