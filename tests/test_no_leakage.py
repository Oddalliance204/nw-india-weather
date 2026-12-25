"""Automated anti-leakage and schema assertions for the NW India weather pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd

from nw_weather.config import load_stations_df
from nw_weather.features.build_features import build_feature_matrix, get_feature_columns


def test_recent_obs_strictly_causal() -> None:
    """Verify recent-obs features never use observations at or after init_time_utc."""
    stations_df = load_stations_df().head(1)
    sid = stations_df["station_id"].iloc[0]

    times = pd.date_range("2025-01-01 00:00", periods=40, freq="3h", tz="UTC")
    obs_df = pd.DataFrame(
        {
            "station_id": sid,
            "valid_time_utc": times,
            "t2m_obs": np.linspace(10.0, 20.0, len(times)),
            "precip_3h_obs": 0.0,
            "ws10m_obs": 2.0,
            "rh2m_obs": 60.0,
        }
    )
    # Inject an unmistakable +100°C spike AFTER init_time_utc (2025-01-04 00:00 UTC)
    init_t = pd.Timestamp("2025-01-04 00:00", tz="UTC")
    obs_df.loc[obs_df["valid_time_utc"] >= init_t, "t2m_obs"] = 120.0

    clim_df = pd.DataFrame(
        {
            "station_id": sid,
            "day_of_year": list(range(1, 367)) * 8,
            "utc_hour": sum([[h] * 366 for h in (0, 3, 6, 9, 12, 15, 18, 21)], []),
            "t2m_clim_mean": 15.0,
            "t2m_clim_std": 2.0,
            "t2m_clim_p10": 12.0,
            "t2m_clim_p50": 15.0,
            "t2m_clim_p90": 18.0,
            "ws10m_clim_mean": 2.0,
            "ws10m_clim_std": 0.5,
            "ws10m_clim_p90": 3.0,
            "precip_3h_clim_mean": 0.1,
            "precip_3h_clim_p90": 0.5,
            "precip_3h_clim_p99": 2.0,
            "pop_3h_clim_0p1": 0.05,
            "pop_3h_clim_5p0": 0.01,
        }
    )

    fc_times = pd.date_range(init_t + pd.Timedelta(hours=3), periods=8, freq="3h", tz="UTC")
    fc_df = pd.DataFrame(
        {
            "station_id": sid,
            "model": "ecmwf_ifs",
            "init_time_utc": init_t,
            "valid_time_utc": fc_times,
            "lead_hours": [3, 6, 9, 12, 15, 18, 21, 24],
            "t2m": 15.0,
            "precip_3h": 0.0,
            "ws10m": 2.0,
            "wd10m": 270.0,
            "td2m": 10.0,
            "rh2m": 70.0,
            "mslp": 1015.0,
            "cloud": 20.0,
            "swrad": 100.0,
            "model_elev_m": 210.0,
        }
    )

    feat = build_feature_matrix(fc_df, clim_df, obs_df=obs_df, stations_df=stations_df, include_targets=True)
    # If leakage occurred, recent_24h_t2m_anom or ens_diurnal_t2m_bias would explode from the +100°C future spike!
    assert (feat["recent_24h_t2m_anom"].dropna() < 10.0).all(), "Data leakage detected in recent_24h_t2m_anom!"
    assert (feat["ens_diurnal_t2m_bias"].dropna().abs() < 20.0).all(), "Data leakage detected in ens_diurnal_t2m_bias!"
    assert "t2m_obs" not in get_feature_columns(feat)
    assert "precip_3h_obs" not in get_feature_columns(feat)
    assert "ws10m_obs" not in get_feature_columns(feat)


if __name__ == "__main__":
    test_recent_obs_strictly_causal()
    print("All anti-leakage tests passed!")
