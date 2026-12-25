"""Run all open-source data ingestion steps for NW India 7-day forecasting."""

from __future__ import annotations

import logging
import time

from nw_weather.ingest.climatology import build_climatology
from nw_weather.ingest.forecasts_archive import fetch_historical_forecasts
from nw_weather.ingest.forecasts_live import fetch_live_forecasts
from nw_weather.ingest.imd_client import fetch_imd_snapshot
from nw_weather.ingest.observations import fetch_observations


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    t0 = time.time()

    logging.info("=== [1/5] Fetching Live IMD & Indian Synoptic City Temperatures ===")
    imd_df = fetch_imd_snapshot()
    logging.info("IMD/Synoptic live temps: %d/%d stations", imd_df["imd_current_temp_c"].notna().sum(), len(imd_df))

    logging.info("=== [2/5] Fetching Live 7-Day Multi-Model WD Forecasts (IFS, AIFS, GFS, ICON, GEM + Upper-Air) ===")
    surf_live, upper_live = fetch_live_forecasts(batch_size=5)
    logging.info(
        "Live surface=%d rows (models=%s), upper-air=%d rows",
        len(surf_live),
        surf_live["model"].unique().tolist() if not surf_live.empty else [],
        len(upper_live),
    )

    logging.info("=== [3/5] Building 30-Year (1995-2024) 3-Hourly ERA5-Land Climatology ===")
    clim_df = build_climatology(force=False)
    logging.info("Climatology ready: %d rows", len(clim_df))

    logging.info("=== [4/5] Fetching 3-Hourly Ground-Truth Observations (2025-01-01..present) ===")
    obs_df = fetch_observations(start_date="2025-01-01", batch_size=5, force=False)
    logging.info("Observations ready: %d rows", len(obs_df))

    logging.info("=== [5/5] Fetching Multi-Model Lead-Time Historical Forecasts (2025-01-01..yesterday) ===")
    arch = fetch_historical_forecasts(start_date="2025-01-01", batch_size=5, force=False)
    for k, df in arch.items():
        logging.info("Archive %-10s: %d rows (%s .. %s)", k, len(df), df["valid_time_utc"].min(), df["valid_time_utc"].max())

    logging.info("All data ingestion finished in %.1f seconds!", time.time() - t0)


if __name__ == "__main__":
    main()
