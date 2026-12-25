"""Backfill full Winter 2025-26 Western Disturbance & IGP Fog season (Dec 2025 - Mar 2026)."""

from __future__ import annotations

import logging
import time

import pandas as pd

from nw_weather.config import DATA_DIR, ensure_dirs, load_models_config, load_stations
from nw_weather.ingest.forecasts_archive import BASE_VARS, _parse_prev_runs_item
from nw_weather.ingest.http_utils import get_json

logger = logging.getLogger(__name__)


def fetch_winter_2025_26(
    start_date: str = "2025-12-01",
    end_date: str = "2026-03-15",
    batch_size: int = 5,
    force: bool = False,
) -> None:
    ensure_dirs()
    cfg = load_models_config()
    stations = load_stations()
    url = cfg["endpoints"]["open_meteo_previous_runs"]
    prev_days = [0, 1, 2, 3, 4, 5, 6]
    models = [k for k, v in cfg["models"].items() if v.get("supports_previous_runs", False)]

    hourly_fields = [
        f"{v}{'' if k == 0 else f'_previous_day{k}'}"
        for k in prev_days
        for v in BASE_VARS
    ]
    hourly_str = ",".join(hourly_fields)

    for model_key in models:
        out_path = DATA_DIR / "raw_forecasts" / f"archive_winter25_{model_key}.parquet"
        if out_path.exists() and not force:
            logger.info("Winter 25-26 archive already exists for %s", model_key)
            continue

        om_model = cfg["models"][model_key]["open_meteo_id"]
        parts: list[pd.DataFrame] = []
        for i in range(0, len(stations), batch_size):
            batch = stations[i : i + batch_size]
            params = {
                "latitude": ",".join(str(s.lat) for s in batch),
                "longitude": ",".join(str(s.lon) for s in batch),
                "start_date": start_date,
                "end_date": end_date,
                "hourly": hourly_str,
                "models": om_model,
                "wind_speed_unit": "ms",
                "timezone": "UTC",
            }
            try:
                payload = get_json(url, params=params, timeout=90.0)
                items = payload if isinstance(payload, list) else [payload]
                for st, item in zip(batch, items):
                    parsed = _parse_prev_runs_item(item, st.station_id, model_key, prev_days)
                    if not parsed.empty:
                        parts.append(parsed)
                logger.info("[winter25 %s] Batch %d/%d done", model_key, (i // batch_size) + 1, (len(stations) + batch_size - 1) // batch_size)
            except Exception as exc:
                logger.warning("[winter25 %s] Batch %d failed: %s", model_key, i, exc)
            time.sleep(1.5)

        if parts:
            df = pd.concat(parts, ignore_index=True)
            df = df.drop_duplicates(subset=["station_id", "init_time_utc", "lead_hours"])
            df = df.sort_values(["station_id", "init_time_utc", "lead_hours"]).reset_index(drop=True)
            df.to_parquet(out_path, index=False)
            logger.info("Saved %s (%d rows)", out_path.name, len(df))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    fetch_winter_2025_26()
