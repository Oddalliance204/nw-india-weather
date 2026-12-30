"""Single-command autonomous 24/7 cloud forecast + verification cycle (GitHub Actions -> Cloudflare).

Steps:
  1. Refresh live IMD & IMD/AAI synoptic observations (including VIDD Safdarjung)
  2. Catch up last 16 days of real IEM METAR observations into station_truth_3h.parquet
     (guarantees zero missed overnight readings + feeds causal Phase 2A station EWMA)
  3. Refresh last 16 days of 3-hourly observations (causal bias + rainfall/wind verification)
  4. Fetch live 7-day 3-hourly 5-model forecasts (ECMWF IFS, AIFS, GFS, ICON, GEM + upper-air)
  5. Run Phase 2A Station-Truth Calibrated ML + CQR inference, freeze run into the 30-day
     permanent ledger, and score all past frozen runs against arrived real observations
  6. Export static assets bundle into cloudflare/public/ + nwindweather-cloudflare.zip
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone

import pandas as pd

from nw_weather.config import DATA_DIR
from nw_weather.export_static import export_static_bundle
from nw_weather.inference.predict_7d import run_live_inference
from nw_weather.ingest.forecasts_live import fetch_live_forecasts
from nw_weather.ingest.imd_client import fetch_imd_snapshot
from nw_weather.ingest.imd_extremes import fetch_imd_daily_extremes
from nw_weather.ingest.observations import fetch_observations
from nw_weather.ingest.station_truth import refresh_recent_station_truth
from nw_weather.ingest.synoptic_grid import fetch_subcontinent_wind_grid


def _refresh_observations_incremental(days: int = 16) -> pd.DataFrame:
    """Fetch last N days of 3h observations and merge into obs_3h.parquet without erasing history."""
    obs_path = DATA_DIR / "observations" / "obs_3h.parquet"
    existing = pd.read_parquet(obs_path) if obs_path.exists() else pd.DataFrame()
    start_nd = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%d")
    recent = fetch_observations(start_date=start_nd, batch_size=5, force=True)
    if existing.empty:
        return recent
    existing["valid_time_utc"] = pd.to_datetime(existing["valid_time_utc"], utc=True)
    recent["valid_time_utc"] = pd.to_datetime(recent["valid_time_utc"], utc=True)
    merged = (
        pd.concat([existing, recent], ignore_index=True)
        .drop_duplicates(subset=["station_id", "valid_time_utc"], keep="last")
        .sort_values(["station_id", "valid_time_utc"])
        .reset_index(drop=True)
    )
    merged.to_parquet(obs_path, index=False)
    return merged


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    logging.info("=== [1/6] Refreshing live IMD & IMD/AAI Synoptic city observations ===")
    imd_df = fetch_imd_snapshot()
    logging.info("Live IMD/Synoptic stations reporting: %d/%d", imd_df["imd_current_temp_c"].notna().sum(), len(imd_df))
    try:
        ext = fetch_imd_daily_extremes()
        logging.info("IMD/WMO daily district extremes: %d NW India observatories (%s)", ext.get("station_count", 0), ext.get("obs_date_label", "—"))
    except Exception as exc:
        logging.warning("IMD daily district extremes skipped: %s", exc)

    logging.info("=== [2/6] Catching up last 16 days of real IEM METAR station-truth readings ===")
    st_df = refresh_recent_station_truth(days=16)
    logging.info("Station-truth archive ready: %d rows across %d stations", len(st_df), st_df["station_id"].nunique() if not st_df.empty else 0)

    logging.info("=== [3/6] Merging last 16 days of 3-hourly observations into historical obs archive ===")
    obs_df = _refresh_observations_incremental(days=16)
    logging.info("Observations archive ready: %d rows", len(obs_df))

    logging.info("=== [4/6] Fetching live 5-model 7-day forecasts + upper-air WD diagnostics ===")
    surf, upper = fetch_live_forecasts(batch_size=5)
    logging.info("Live surface=%d rows, upper-air=%d rows", len(surf), len(upper))
    try:
        fetch_subcontinent_wind_grid()
    except Exception as exc:
        logging.warning("Synoptic wind grid fetch skipped: %s", exc)

    logging.info("=== [5/6] Running Phase 2A Station-Truth Calibrated ML + 30-day ledger scoring ===")
    f3h, daily = run_live_inference()
    logging.info("Generated %d 3-hourly forecast rows (%d daily rows)", len(f3h), len(daily))

    logging.info("=== [6/6] Exporting Cloudflare Workers static bundle ===")
    export_static_bundle()
    logging.info("Autonomous cloud forecast & verification cycle complete!")


if __name__ == "__main__":
    main()
