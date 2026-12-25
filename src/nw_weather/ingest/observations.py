"""Fetch 3-hourly ground-truth observations (ERA5-Land archive + recent days) for NW India stations."""

from __future__ import annotations

import logging
import time
from datetime import datetime, timedelta, timezone

import pandas as pd

from nw_weather.config import DATA_DIR, ensure_dirs, load_models_config, load_stations
from nw_weather.ingest.http_utils import get_json

logger = logging.getLogger(__name__)


def _parse_obs_item(item: dict, station_id: str) -> pd.DataFrame:
    hourly = item["hourly"]
    df = pd.DataFrame(
        {
            "valid_time_utc": pd.to_datetime(hourly["time"], utc=True),
            "t2m_obs": pd.to_numeric(hourly["temperature_2m"], errors="coerce"),
            "precip_1h": pd.to_numeric(hourly["precipitation"], errors="coerce"),
            "ws10m_obs": pd.to_numeric(hourly["wind_speed_10m"], errors="coerce"),
            "wd10m_obs": pd.to_numeric(hourly["wind_direction_10m"], errors="coerce"),
            "td2m_obs": pd.to_numeric(hourly["dew_point_2m"], errors="coerce"),
            "rh2m_obs": pd.to_numeric(hourly["relative_humidity_2m"], errors="coerce"),
            "mslp_obs": pd.to_numeric(hourly["pressure_msl"], errors="coerce"),
        }
    )
    df["precip_3h_obs"] = df["precip_1h"].rolling(window=3, min_periods=1).sum()
    df = df[df["valid_time_utc"].dt.hour % 3 == 0].copy()
    df["station_id"] = station_id
    df["obs_elev_m"] = float(item.get("elevation", float("nan")))
    return df[
        [
            "station_id",
            "valid_time_utc",
            "t2m_obs",
            "precip_3h_obs",
            "ws10m_obs",
            "wd10m_obs",
            "td2m_obs",
            "rh2m_obs",
            "mslp_obs",
            "obs_elev_m",
        ]
    ]


def fetch_observations(
    start_date: str = "2024-03-01",
    end_date: str | None = None,
    batch_size: int = 5,
    force: bool = False,
) -> pd.DataFrame:
    """Fetch 3-hourly ERA5-Land/reanalysis ground truth across all 25 stations.

    Also stitches the most recent 7 days from Open-Meteo best-match analysis so
    recent-bias features work right up to the live forecast cycle.
    """
    ensure_dirs()
    out_path = DATA_DIR / "observations" / "obs_3h.parquet"
    if out_path.exists() and not force:
        logger.info("Loading existing observations from %s", out_path)
        return pd.read_parquet(out_path)

    cfg = load_models_config()
    stations = load_stations()
    archive_url = cfg["endpoints"]["open_meteo_archive"]
    forecast_url = cfg["endpoints"]["open_meteo_forecast"]

    now_utc = datetime.now(timezone.utc)
    if end_date is None:
        # ERA5 archive has ~5-day lag; fetch archive up to today-5d
        archive_end = (now_utc - timedelta(days=5)).strftime("%Y-%m-%d")
    else:
        archive_end = end_date

    hourly_vars = "temperature_2m,precipitation,wind_speed_10m,wind_direction_10m,dew_point_2m,relative_humidity_2m,pressure_msl"
    parts: list[pd.DataFrame] = []

    for i in range(0, len(stations), batch_size):
        batch = stations[i : i + batch_size]
        logger.info(
            "Fetching archive observations (%s to %s) for batch %d/%d...",
            start_date,
            archive_end,
            (i // batch_size) + 1,
            (len(stations) + batch_size - 1) // batch_size,
        )
        params = {
            "latitude": ",".join(str(s.lat) for s in batch),
            "longitude": ",".join(str(s.lon) for s in batch),
            "start_date": start_date,
            "end_date": archive_end,
            "hourly": hourly_vars,
            "wind_speed_unit": "ms",
            "timezone": "UTC",
        }
        payload = get_json(archive_url, params=params, timeout=60.0)
        items = payload if isinstance(payload, list) else [payload]
        for st, item in zip(batch, items):
            parts.append(_parse_obs_item(item, st.station_id))
        time.sleep(0.4)

    # Stitch most recent 7 days (past_days=7, forecast_days=0) for live recent-bias continuity
    for i in range(0, len(stations), batch_size):
        batch = stations[i : i + batch_size]
        params = {
            "latitude": ",".join(str(s.lat) for s in batch),
            "longitude": ",".join(str(s.lon) for s in batch),
            "hourly": hourly_vars,
            "past_days": 7,
            "forecast_days": 0,
            "wind_speed_unit": "ms",
            "timezone": "UTC",
        }
        try:
            payload = get_json(forecast_url, params=params, timeout=30.0)
            items = payload if isinstance(payload, list) else [payload]
            for st, item in zip(batch, items):
                recent_df = _parse_obs_item(item, st.station_id)
                recent_df = recent_df[recent_df["valid_time_utc"] <= pd.Timestamp(now_utc)]
                parts.append(recent_df)
        except Exception as exc:
            logger.warning("Recent 7-day obs stitch failed for batch: %s", exc)
        time.sleep(0.3)

    obs = pd.concat(parts, ignore_index=True)
    # Prefer archive (first) over recent analysis where they overlap
    obs = obs.drop_duplicates(subset=["station_id", "valid_time_utc"], keep="first")
    obs = obs.sort_values(["station_id", "valid_time_utc"]).reset_index(drop=True)
    obs.to_parquet(out_path, index=False)
    logger.info("Saved %d observation rows (%s to %s) to %s", len(obs), obs["valid_time_utc"].min(), obs["valid_time_utc"].max(), out_path)
    return obs


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    df = fetch_observations()
    print(df.tail(5).to_string(index=False))
