"""Fetch lightweight synoptic wind grid covering the entire Indian Subcontinent + WD/Monsoon basins.

Domain: 8°N–42°N, 52°E–97°E (Iran, Afghanistan, Pakistan, India, Arabian Sea, Bay of Bengal, Tibet).
Resolution: 8x10 = 80 points (~5° spacing), 4 HTTP calls to Open-Meteo GFS, 5 altitude levels:
  10m Surface, 850 hPa (~1.5 km), 700 hPa (~3 km), 500 hPa (~5.5 km WD), 300 hPa (~9 km Jet).
Stored compactly in data/live_forecasts/synoptic_wind_grid.json for Windy-style streamline flow.
"""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from nw_weather.config import DATA_DIR, ensure_dirs, load_models_config
from nw_weather.ingest.http_utils import get_json

logger = logging.getLogger(__name__)

GRID_LATS = [8, 13, 18, 23, 28, 33, 38, 42]
GRID_LONS = [52, 57, 62, 67, 72, 77, 82, 87, 92, 97]

WIND_LEVELS = [
    ("10m", "wind_speed_10m", "wind_direction_10m"),
    ("850", "wind_speed_850hPa", "wind_direction_850hPa"),
    ("700", "wind_speed_700hPa", "wind_direction_700hPa"),
    ("500", "wind_speed_500hPa", "wind_direction_500hPa"),
    ("300", "wind_speed_300hPa", "wind_direction_300hPa"),
]

HOURLY_VARS = [v for _, ws, wd in WIND_LEVELS for v in (ws, wd)] + ["geopotential_height_500hPa"]

SYNOPTIC_GRID_PATH = DATA_DIR / "live_forecasts" / "synoptic_wind_grid.json"


def fetch_subcontinent_wind_grid(batch_size: int = 20) -> Path:
    """Fetch 7-day 3-hourly multi-level winds over the whole Indian subcontinent & save compact JSON."""
    ensure_dirs()
    cfg = load_models_config()
    url = cfg["endpoints"]["open_meteo_forecast"]

    coords: list[tuple[float, float]] = [(float(lat), float(lon)) for lat in GRID_LATS for lon in GRID_LONS]
    n_pts = len(coords)

    now_utc = datetime.now(timezone.utc)
    cycle_hour = (now_utc.hour // 6) * 6
    init_utc = pd.Timestamp(now_utc.replace(hour=cycle_hour, minute=0, second=0, microsecond=0))

    raw_items: list[dict[str, Any]] = []
    for i in range(0, n_pts, batch_size):
        batch = coords[i : i + batch_size]
        params = {
            "latitude": ",".join(f"{lat:.1f}" for lat, _ in batch),
            "longitude": ",".join(f"{lon:.1f}" for _, lon in batch),
            "hourly": ",".join(HOURLY_VARS),
            "models": "gfs_global",
            "past_days": 0,
            "forecast_days": 8,
            "wind_speed_unit": "ms",
            "timezone": "UTC",
        }
        payload = get_json(url, params=params, timeout=45.0, max_retries=4, base_sleep=2.0)
        items = payload if isinstance(payload, list) else [payload]
        if len(items) != len(batch):
            raise RuntimeError(f"Expected {len(batch)} grid items, got {len(items)}")
        raw_items.extend(items)
        time.sleep(0.25)

    times = pd.to_datetime(raw_items[0]["hourly"]["time"], utc=True)
    mask_3h = (times.hour % 3 == 0) & (times >= init_utc) & (times <= init_utc + pd.Timedelta(days=8))
    valid_idx = np.where(mask_3h)[0]

    frames: list[dict[str, Any]] = []
    for ti in valid_idx:
        t_iso = times[ti].isoformat()
        levels_out: dict[str, list[list[float | int] | None]] = {}
        for lvl_key, ws_var, wd_var in WIND_LEVELS:
            vec_list: list[list[float | int] | None] = []
            for item in raw_items:
                ws_v = item["hourly"].get(ws_var, [None])[ti]
                wd_v = item["hourly"].get(wd_var, [None])[ti]
                if ws_v is None or wd_v is None:
                    vec_list.append(None)
                else:
                    ws_kmh = round(float(ws_v) * 3.6, 1)
                    flow_deg = int(round((float(wd_v) + 180.0) % 360.0)) % 360
                    vec_list.append([ws_kmh, flow_deg])
            levels_out[lvl_key] = vec_list
        frames.append({"valid_time_utc": t_iso, "levels": levels_out})

    payload_out = {
        "init_time_utc": init_utc.isoformat(),
        "source": "NOAA GFS Global 0.25° (subcontinent synoptic grid)",
        "domain": {"lat_min": min(GRID_LATS), "lat_max": max(GRID_LATS), "lon_min": min(GRID_LONS), "lon_max": max(GRID_LONS)},
        "points": [[lat, lon] for lat, lon in coords],
        "frame_count": len(frames),
        "frames": frames,
    }
    SYNOPTIC_GRID_PATH.write_text(json.dumps(payload_out, separators=(",", ":")), encoding="utf-8")
    size_kb = SYNOPTIC_GRID_PATH.stat().st_size / 1024.0
    logger.info("Saved subcontinent wind grid: %d pts x %d frames x 5 levels (%.1f KB)", n_pts, len(frames), size_kb)
    return SYNOPTIC_GRID_PATH


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = fetch_subcontinent_wind_grid()
    print(f"Wrote {p} ({p.stat().st_size / 1024:.1f} KB)")
