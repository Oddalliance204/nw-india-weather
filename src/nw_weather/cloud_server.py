"""Google Cloud Run entrypoint: ensures live predictions exist, serves FastAPI, refreshes every 6h."""

from __future__ import annotations

import logging
import os
import threading
import time
from datetime import datetime, timezone

import uvicorn

from nw_weather.config import DATA_DIR, ensure_dirs
from nw_weather.inference.predict_7d import run_live_inference
from nw_weather.ingest.forecasts_live import fetch_live_forecasts
from nw_weather.ingest.imd_client import fetch_imd_snapshot
from nw_weather.ingest.imd_extremes import fetch_imd_daily_extremes
from nw_weather.ingest.station_truth import refresh_recent_station_truth
from nw_weather.ingest.synoptic_grid import fetch_subcontinent_wind_grid
from nw_weather.run_cloud_cycle import _refresh_observations_incremental

logger = logging.getLogger(__name__)

REFRESH_INTERVAL_SECONDS = 6 * 3600  # 6 hours


def _run_refresh_cycle(include_obs: bool = True) -> None:
    try:
        logger.info("Cloud Run refresh: polling live IMD/METAR...")
        fetch_imd_snapshot()
        try:
            logger.info("Cloud Run refresh: fetching IMD/WMO daily district extremes...")
            fetch_imd_daily_extremes()
        except Exception as exc:
            logger.warning("IMD daily district extremes skipped: %s", exc)
        if include_obs:
            try:
                refresh_recent_station_truth(days=16)
            except Exception as exc:
                logger.warning("Station-truth catch-up skipped: %s", exc)
            try:
                _refresh_observations_incremental(days=16)
            except Exception as exc:
                logger.warning("Obs_3h incremental merge skipped: %s", exc)
        logger.info("Cloud Run refresh: fetching 5 live global models...")
        fetch_live_forecasts(batch_size=5)
        try:
            logger.info("Cloud Run refresh: fetching Indian-Subcontinent synoptic wind grid...")
            fetch_subcontinent_wind_grid()
        except Exception as exc:
            logger.warning("Synoptic wind grid fetch skipped: %s", exc)
        logger.info("Cloud Run refresh: running Phase 2C inference & ledger scoring...")
        run_live_inference()
        logger.info("Cloud Run refresh complete!")
    except Exception as exc:
        logger.exception("Cloud Run refresh cycle failed: %s", exc)


def _background_loop(run_immediately: bool = False) -> None:
    if run_immediately:
        _run_refresh_cycle(include_obs=False)
    while True:
        time.sleep(REFRESH_INTERVAL_SECONDS)
        _run_refresh_cycle(include_obs=True)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ensure_dirs()

    pred_path = DATA_DIR / "predictions" / "forecast_7d_latest.parquet"
    need_initial = True
    if pred_path.exists():
        age_h = (datetime.now(timezone.utc).timestamp() - pred_path.stat().st_mtime) / 3600.0
        need_initial = age_h >= 6.0

    # NEVER block uvicorn startup with a 60s fetch! Start serving immediately from baked/ledger
    # snapshot while refreshing live models + synoptic grid in the background thread.
    if need_initial:
        logger.info("No fresh forecast snapshot found on boot; starting background refresh immediately...")
    elif not (DATA_DIR / "live_forecasts" / "synoptic_wind_grid.json").exists():
        def _init_grid() -> None:
            try:
                logger.info("Fetching initial Indian-Subcontinent synoptic wind grid in background...")
                fetch_subcontinent_wind_grid()
            except Exception as exc:
                logger.warning("Initial synoptic wind grid fetch skipped: %s", exc)
        threading.Thread(target=_init_grid, daemon=True).start()

    t = threading.Thread(target=_background_loop, kwargs={"run_immediately": need_initial}, daemon=True)
    t.start()

    port = int(os.getenv("PORT", "8080"))
    uvicorn.run("nw_weather.api.app:app", host="0.0.0.0", port=port, log_level="info")


if __name__ == "__main__":
    main()
