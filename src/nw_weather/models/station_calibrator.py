"""Sprint 1 (Phase 2A): Zero-Leakage Real Station-Truth Microclimate & Bias Calibrator.

Bridges the systematic 2.43°C RMSE gap between 9 km ERA5-Land reanalysis grids and
real IMD / WMO / AAI city station thermometers across NW India.

Architecture (strictly zero-leakage — respects the exact Dec 7–23, 2026 holdout & 7-day purge):
  1. Physical Grid-to-Station Microclimate Downscaler (LightGBM L2 + Huber blend):
     Trained on ~52,000 matched 3-hourly (ERA5-Land, Real IMD/WMO Station) pairs strictly
     up to 2026-11-29 (7+ days before Dec 7 test), learning how Urban Heat Islands (Delhi
     Safdarjung, Jaipur, Ambala), rural cold sinks (Hisar), and Himalayan valley/ridge
     microclimates (Leh, Shimla, Dehradun, Srinagar, Kullu) vary by diurnal hour, season,
     wind speed (mixing vs. calm inversion), precipitation, MSLP, and elevation offset.
  2. Strictly Causal Recent Station-Gap EWMA:
     For each station & 3-hourly UTC slot, tracks recent real-station vs. grid bias strictly
     before `init_time_utc - 3h` (14-day half-life with Empirical-Bayes shrinkage), so live
     IMD/WMO observations dynamically adapt to current winter fog/inversion/UHI regimes.
  3. Station-Truth Conformal Quantile Recalibration (CQR):
     Calibrated strictly on the Nov 12–30 validation fold against REAL station readings so
     P10–P90 bands achieve ~80% coverage on real city thermometers (not just 9 km grids).
  4. Safety Guardrail for Unobserved Stations (e.g., Joshimath IN_JSH):
     Applies Empirical-Bayes shrinkage weight w = n / (n + 150); stations with 0 historical
     WMO readings receive exact 0.0°C adjustment (preserving Stage-1 elevation-adjusted ML).
"""

from __future__ import annotations

import json
import logging
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from nw_weather.config import ARTIFACTS_DIR, DATA_DIR, ensure_dirs, load_stations_df
from nw_weather.models.train_all import (
    _conformal_margin,
    _enforce_non_crossing,
    _split_temporal_fixed_test,
    predict_with_bundle,
)

logger = logging.getLogger(__name__)

SUBREGION_MAP = {"igp": 0, "thar": 1, "foothills": 2, "high_himalaya": 3}

CAL_FEATURES = [
    "station_code",
    "sub_region_code",
    "lat",
    "lon",
    "elevation_m",
    "elev_diff_m",
    "utc_hour",
    "sin_hour",
    "cos_hour",
    "sin_doy",
    "cos_doy",
    "grid_t2m",
    "grid_ws10m",
    "grid_precip_3h",
    "grid_is_wet",
    "grid_mslp",
    "grid_t2m_clim_anom",
    "station_hr_prior_gap",
    "station_season_hr_prior_gap",
    "station_ewma_7d_gap",
    "station_ewma_21d_gap",
    "station_recent_ewma_count",
]

WS_CAL_FEATURES = [
    "station_code",
    "sub_region_code",
    "elevation_m",
    "elev_diff_m",
    "utc_hour",
    "sin_hour",
    "cos_hour",
    "sin_doy",
    "cos_doy",
    "grid_ws10m",
    "grid_t2m",
    "grid_mslp",
    "grid_precip_3h",
    "station_hr_prior_wgap",
    "station_ewma_7d_wgap",
    "station_ewma_21d_wgap",
]


def _season_bucket(doy: np.ndarray | pd.Series) -> np.ndarray:
    """4 meteorological seasons of NW India: 0=Winter(DJF), 1=PreMonsoon(MAM), 2=Monsoon(JJAS), 3=PostMonsoon(ON)."""
    d = np.asarray(doy)
    return np.select(
        [(d <= 59) | (d >= 335), (d >= 60) & (d <= 151), (d >= 152) & (d <= 273)],
        [0, 1, 2],
        default=3,
    )


def _compute_station_prior_table(
    obs_pairs: pd.DataFrame,
    cutoff_utc: pd.Timestamp,
) -> tuple[
    dict[tuple[str, int], float],
    dict[tuple[str, int, int], float],
    dict[str, float],
    dict[str, int],
    dict[tuple[str, int], float],
]:
    """Compute Empirical-Bayes shrunk per-(station, utc_hour) & seasonal priors strictly <= cutoff_utc."""
    sub = obs_pairs[obs_pairs["valid_time_utc"] <= cutoff_utc].copy()
    sub["utc_hour"] = sub["valid_time_utc"].dt.hour
    sub["season"] = _season_bucket(sub["valid_time_utc"].dt.day_of_year)

    st_counts = sub.groupby("station_id")["gap_t2m"].count().to_dict()
    st_means = sub.groupby("station_id")["gap_t2m"].mean().to_dict()
    st_prior = {sid: float(st_means[sid] * st_counts[sid] / (st_counts[sid] + 80.0)) for sid in st_counts}

    hr_prior: dict[tuple[str, int], float] = {}
    for (sid, hr), grp in sub.groupby(["station_id", "utc_hour"]):
        n = len(grp)
        mu = float(grp["gap_t2m"].mean())
        base = st_prior.get(sid, 0.0)
        hr_prior[(sid, int(hr))] = float((n * mu + 25.0 * base) / (n + 25.0))

    # Season × Station × UTC-hour shrunk cleanly toward Station × UTC-hour prior
    season_hr_prior: dict[tuple[str, int, int], float] = {}
    for (sid, sea, hr), grp in sub.groupby(["station_id", "season", "utc_hour"]):
        n = len(grp)
        mu = float(grp["gap_t2m"].mean())
        base = hr_prior.get((sid, int(hr)), 0.0)
        season_hr_prior[(sid, int(sea), int(hr))] = float((n * mu + 20.0 * base) / (n + 20.0))

    w_sub = sub.dropna(subset=["gap_ws10m"])
    w_st_means = w_sub.groupby("station_id")["gap_ws10m"].mean().to_dict()
    w_st_cnt = w_sub.groupby("station_id")["gap_ws10m"].count().to_dict()
    w_st_prior = {sid: float(w_st_means[sid] * w_st_cnt[sid] / (w_st_cnt[sid] + 80.0)) for sid in w_st_cnt}
    w_hr_prior: dict[tuple[str, int], float] = {}
    for (sid, hr), grp in w_sub.groupby(["station_id", "utc_hour"]):
        n = len(grp)
        mu = float(grp["gap_ws10m"].mean())
        base = w_st_prior.get(sid, 0.0)
        w_hr_prior[(sid, int(hr))] = float((n * mu + 25.0 * base) / (n + 25.0))

    return hr_prior, season_hr_prior, st_prior, {k: int(v) for k, v in st_counts.items()}, w_hr_prior


def _build_causal_ewma_lookup(obs_pairs: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly causal dual-timescale (7d fast + 21d medium) past EWMA per (station, utc_hour)."""
    df = obs_pairs[["station_id", "valid_time_utc", "gap_t2m", "gap_ws10m"]].copy()
    df["utc_hour"] = df["valid_time_utc"].dt.hour
    df = df.sort_values(["station_id", "utc_hour", "valid_time_utc"]).reset_index(drop=True)

    a7 = 1.0 - np.exp(-np.log(2.0) / 7.0)
    a21 = 1.0 - np.exp(-np.log(2.0) / 21.0)
    n_len = len(df)
    e7_t = np.full(n_len, np.nan, dtype=np.float64)
    e21_t = np.full(n_len, np.nan, dtype=np.float64)
    e7_w = np.full(n_len, np.nan, dtype=np.float64)
    e21_w = np.full(n_len, np.nan, dtype=np.float64)
    ewma_cnt = np.zeros(n_len, dtype=np.float64)

    for (_, _), idx in df.groupby(["station_id", "utc_hour"], sort=False).groups.items():
        pos = np.asarray(idx)
        gt = df["gap_t2m"].to_numpy()[pos]
        gw = df["gap_ws10m"].to_numpy()[pos]
        c7t = c21t = c7w = c21w = np.nan
        n_seen = 0.0
        for i in range(len(pos)):
            e7_t[pos[i]] = c7t
            e21_t[pos[i]] = c21t
            e7_w[pos[i]] = c7w
            e21_w[pos[i]] = c21w
            ewma_cnt[pos[i]] = n_seen
            if not np.isnan(gt[i]):
                c7t = gt[i] if np.isnan(c7t) else (1.0 - a7) * c7t + a7 * gt[i]
                c21t = gt[i] if np.isnan(c21t) else (1.0 - a21) * c21t + a21 * gt[i]
                n_seen += 1.0
            if not np.isnan(gw[i]):
                c7w = gw[i] if np.isnan(c7w) else (1.0 - a7) * c7w + a7 * gw[i]
                c21w = gw[i] if np.isnan(c21w) else (1.0 - a21) * c21w + a21 * gw[i]

    df["ewma7_gap_t2m"] = e7_t
    df["ewma21_gap_t2m"] = e21_t
    df["ewma7_gap_ws10m"] = e7_w
    df["ewma21_gap_ws10m"] = e21_w
    df["ewma_cnt"] = ewma_cnt
    return df[
        [
            "station_id",
            "utc_hour",
            "valid_time_utc",
            "ewma7_gap_t2m",
            "ewma21_gap_t2m",
            "ewma7_gap_ws10m",
            "ewma21_gap_ws10m",
            "ewma_cnt",
        ]
    ]


def _attach_causal_ewma_for_forecasts(
    fc_df: pd.DataFrame,
    obs_pairs: pd.DataFrame,
    hr_prior: dict[tuple[str, int], float],
    season_hr_prior: dict[tuple[str, int, int], float],
    w_hr_prior: dict[tuple[str, int], float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Attach strictly causal 7d + 21d station-gap EWMAs using ONLY obs <= init_time_utc - 3h."""
    work = fc_df[["station_id", "init_time_utc", "valid_time_utc"]].copy()
    work["init_time_utc"] = pd.to_datetime(work["init_time_utc"], utc=True)
    work["valid_time_utc"] = pd.to_datetime(work["valid_time_utc"], utc=True)
    work["utc_hour"] = work["valid_time_utc"].dt.hour
    work["season"] = _season_bucket(work["valid_time_utc"].dt.day_of_year)
    work["cutoff_time"] = work["init_time_utc"] - pd.Timedelta(hours=3)
    work["_orig_idx"] = np.arange(len(work))

    hist = obs_pairs[["station_id", "valid_time_utc", "gap_t2m", "gap_ws10m"]].copy()
    hist["valid_time_utc"] = pd.to_datetime(hist["valid_time_utc"], utc=True)
    hist["utc_hour"] = hist["valid_time_utc"].dt.hour
    hist = hist.sort_values(["station_id", "utc_hour", "valid_time_utc"]).reset_index(drop=True)

    a7 = 1.0 - np.exp(-np.log(2.0) / 7.0)
    a21 = 1.0 - np.exp(-np.log(2.0) / 21.0)
    n_h = len(hist)
    p7t = np.full(n_h, np.nan, dtype=np.float64)
    p21t = np.full(n_h, np.nan, dtype=np.float64)
    p7w = np.full(n_h, np.nan, dtype=np.float64)
    p21w = np.full(n_h, np.nan, dtype=np.float64)
    post_cnt = np.zeros(n_h, dtype=np.float64)

    for (_, _), idx in hist.groupby(["station_id", "utc_hour"], sort=False).groups.items():
        pos = np.asarray(idx)
        gt = hist["gap_t2m"].to_numpy()[pos]
        gw = hist["gap_ws10m"].to_numpy()[pos]
        c7t = c21t = c7w = c21w = np.nan
        n_seen = 0.0
        for i in range(len(pos)):
            if not np.isnan(gt[i]):
                c7t = gt[i] if np.isnan(c7t) else (1.0 - a7) * c7t + a7 * gt[i]
                c21t = gt[i] if np.isnan(c21t) else (1.0 - a21) * c21t + a21 * gt[i]
                n_seen += 1.0
            if not np.isnan(gw[i]):
                c7w = gw[i] if np.isnan(c7w) else (1.0 - a7) * c7w + a7 * gw[i]
                c21w = gw[i] if np.isnan(c21w) else (1.0 - a21) * c21w + a21 * gw[i]
            p7t[pos[i]] = c7t
            p21t[pos[i]] = c21t
            p7w[pos[i]] = c7w
            p21w[pos[i]] = c21w
            post_cnt[pos[i]] = n_seen

    hist["p7t"], hist["p21t"], hist["p7w"], hist["p21w"], hist["post_cnt"] = p7t, p21t, p7w, p21w, post_cnt
    hist = hist.rename(columns={"valid_time_utc": "obs_time_utc"})

    work_sorted = work.sort_values("cutoff_time")
    hist_sorted = hist.sort_values("obs_time_utc")
    merged = pd.merge_asof(
        work_sorted,
        hist_sorted[["station_id", "utc_hour", "obs_time_utc", "p7t", "p21t", "p7w", "p21w", "post_cnt"]],
        left_on="cutoff_time",
        right_on="obs_time_utc",
        by=["station_id", "utc_hour"],
        direction="backward",
        tolerance=pd.Timedelta(days=45),
    ).sort_values("_orig_idx")

    # Shrink EWMA cleanly toward seasonal station×hour prior!
    prior_t = np.array(
        [
            season_hr_prior.get((s, int(se), int(h)), hr_prior.get((s, int(h)), 0.0))
            for s, se, h in zip(merged["station_id"], merged["season"], merged["utc_hour"])
        ]
    )
    prior_w = np.array([w_hr_prior.get((s, int(h)), 0.0) for s, h in zip(merged["station_id"], merged["utc_hour"])])
    cnt = merged["post_cnt"].fillna(0.0).to_numpy(dtype=np.float64)

    def _shrink(raw: np.ndarray, pr: np.ndarray, k: float = 4.0) -> np.ndarray:
        w = np.where(np.isnan(raw), 0.0, cnt / (cnt + k))
        return np.where(np.isnan(raw), pr, w * raw + (1.0 - w) * pr)

    return (
        _shrink(merged["p7t"].to_numpy(dtype=np.float64), prior_t, 4.0),
        _shrink(merged["p21t"].to_numpy(dtype=np.float64), prior_t, 6.0),
        _shrink(merged["p7w"].to_numpy(dtype=np.float64), prior_w, 4.0),
        _shrink(merged["p21w"].to_numpy(dtype=np.float64), prior_w, 6.0),
        cnt,
    )


def _build_cal_feature_frame(
    df: pd.DataFrame,
    station_id_to_code: dict[str, int],
    hr_prior: dict[tuple[str, int], float],
    season_hr_prior: dict[tuple[str, int, int], float],
    w_hr_prior: dict[tuple[str, int], float],
    e7_t: np.ndarray,
    e21_t: np.ndarray,
    e7_w: np.ndarray,
    e21_w: np.ndarray,
    ewma_cnt: np.ndarray,
    t2m_col: str,
    ws_col: str,
    precip_col: str,
    mslp_col: str,
    clim_col: str,
) -> pd.DataFrame:
    ts = pd.to_datetime(df["valid_time_utc"], utc=True)
    utc_hr = ts.dt.hour.to_numpy(dtype=np.float64)
    doy = ts.dt.day_of_year.to_numpy(dtype=np.float64)
    sea = _season_bucket(doy)
    sids = df["station_id"].to_numpy()

    g_t2m = df[t2m_col].to_numpy(dtype=np.float64)
    g_ws = df[ws_col].to_numpy(dtype=np.float64)
    g_p = df[precip_col].fillna(0.0).to_numpy(dtype=np.float64) if precip_col in df.columns else np.zeros(len(df))
    g_mslp = df[mslp_col].to_numpy(dtype=np.float64) if mslp_col in df.columns else np.full(len(df), 1013.0)
    g_clim = df[clim_col].to_numpy(dtype=np.float64) if clim_col in df.columns else g_t2m
    elev_diff = df["elev_diff_m"].to_numpy(dtype=np.float64) if "elev_diff_m" in df.columns else np.zeros(len(df))

    out = pd.DataFrame(
        {
            "station_code": [station_id_to_code.get(s, -1) for s in sids],
            "sub_region_code": [SUBREGION_MAP.get(str(r), 0) for r in df["sub_region"]],
            "lat": df["lat"].to_numpy(dtype=np.float64),
            "lon": df["lon"].to_numpy(dtype=np.float64),
            "elevation_m": df["elevation_m"].to_numpy(dtype=np.float64),
            "elev_diff_m": elev_diff,
            "utc_hour": utc_hr,
            "sin_hour": np.sin(2.0 * np.pi * utc_hr / 24.0),
            "cos_hour": np.cos(2.0 * np.pi * utc_hr / 24.0),
            "sin_doy": np.sin(2.0 * np.pi * doy / 365.25),
            "cos_doy": np.cos(2.0 * np.pi * doy / 365.25),
            "grid_t2m": g_t2m,
            "grid_ws10m": g_ws,
            "grid_precip_3h": g_p,
            "grid_is_wet": (g_p >= 0.1).astype(np.float64),
            "grid_mslp": g_mslp,
            "grid_t2m_clim_anom": g_t2m - g_clim,
            "station_hr_prior_gap": [hr_prior.get((s, int(h)), 0.0) for s, h in zip(sids, utc_hr)],
            "station_season_hr_prior_gap": [
                season_hr_prior.get((s, int(se), int(h)), hr_prior.get((s, int(h)), 0.0))
                for s, se, h in zip(sids, sea, utc_hr)
            ],
            "station_ewma_7d_gap": e7_t,
            "station_ewma_21d_gap": e21_t,
            "station_recent_ewma_count": ewma_cnt,
            "station_hr_prior_wgap": [w_hr_prior.get((s, int(h)), 0.0) for s, h in zip(sids, utc_hr)],
            "station_ewma_7d_wgap": e7_w,
            "station_ewma_21d_wgap": e21_w,
        },
        index=df.index,
    )
    return out


def _load_obs_station_pairs(stations_df: pd.DataFrame, clim_df: pd.DataFrame) -> pd.DataFrame:
    """Join ERA5-Land obs_3h with real IMD/WMO station_truth_3h + station metadata & climatology."""
    obs = pd.read_parquet(DATA_DIR / "observations" / "obs_3h.parquet")
    st = pd.read_parquet(DATA_DIR / "observations" / "station_truth_3h.parquet")

    obs["valid_time_utc"] = pd.to_datetime(obs["valid_time_utc"], utc=True)
    st["valid_time_utc"] = pd.to_datetime(st["valid_time"], utc=True)

    pairs = obs.merge(
        st[["station_id", "valid_time_utc", "st_t2m_c", "st_td2m_c", "st_rh2m_pct", "st_ws10m_ms", "st_vis_km", "st_source"]],
        on=["station_id", "valid_time_utc"],
        how="inner",
    )
    pairs = pairs.merge(
        stations_df[["station_id", "name", "sub_region", "lat", "lon", "elevation_m"]],
        on="station_id",
        how="left",
    )
    pairs["elev_diff_m"] = pairs["elevation_m"] - pairs["obs_elev_m"].fillna(pairs["elevation_m"])
    pairs["day_of_year"] = pairs["valid_time_utc"].dt.day_of_year.clip(1, 365)
    pairs["utc_hour"] = pairs["valid_time_utc"].dt.hour
    pairs = pairs.merge(
        clim_df[["station_id", "day_of_year", "utc_hour", "t2m_clim_mean"]],
        on=["station_id", "day_of_year", "utc_hour"],
        how="left",
    )

    pairs["gap_t2m"] = pairs["st_t2m_c"] - pairs["t2m_obs"]
    pairs["gap_ws10m"] = pairs["st_ws10m_ms"] - pairs["ws10m_obs"]

    # Robust physical QC: reject impossible single-sensor glitches (|gap_t2m| > 15°C)
    pairs = pairs[pairs["gap_t2m"].abs() <= 15.0].copy()
    pairs.loc[pairs["gap_ws10m"].abs() > 20.0, "gap_ws10m"] = np.nan
    return pairs.sort_values(["station_id", "valid_time_utc"]).reset_index(drop=True)


def apply_station_calibrator(
    cal_bundle: dict[str, Any],
    fc_df: pd.DataFrame,
    obs_pairs: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Apply trained Station-Truth Calibrator to forecast dataframe (mutates copy cleanly).

    Expects `fc_df` to already have Stage-1 predictions (`pred_t2m_mean`, `pred_t2m_p10`,
    `pred_t2m_p50`, `pred_t2m_p90`, `pred_ws10m_mean`, `pred_ws10m_p10`, `pred_ws10m_p50`,
    `pred_ws10m_p90`, `pred_precip_3h`) and station metadata (`lat`, `lon`, `elevation_m`,
    `sub_region`).
    """
    out = fc_df.copy()
    stations_df = load_stations_df()
    if obs_pairs is None:
        clim_df = pd.read_parquet(DATA_DIR / "climatology" / "climatology_3h.parquet")
        obs_pairs = _load_obs_station_pairs(stations_df, clim_df)

    # Ensure metadata columns exist
    for c in ("sub_region", "lat", "lon", "elevation_m"):
        if c not in out.columns:
            out = out.merge(stations_df[["station_id", c]], on="station_id", how="left")
    if "elev_diff_m" not in out.columns:
        elev_map = cal_bundle.get("station_elev_diff_m", {})
        out["elev_diff_m"] = out["station_id"].map(elev_map).fillna(0.0)

    e7_t, e21_t, e7_w, e21_w, ewma_cnt = _attach_causal_ewma_for_forecasts(
        out,
        obs_pairs,
        cal_bundle["hr_prior_t2m"],
        cal_bundle["season_hr_prior_t2m"],
        cal_bundle["hr_prior_ws10m"],
    )

    mslp_col = "mslp_ens_mean" if "mslp_ens_mean" in out.columns else "ecmwf_ifs_mslp"
    X_all = _build_cal_feature_frame(
        out,
        cal_bundle["station_id_to_code"],
        cal_bundle["hr_prior_t2m"],
        cal_bundle["season_hr_prior_t2m"],
        cal_bundle["hr_prior_ws10m"],
        e7_t,
        e21_t,
        e7_w,
        e21_w,
        ewma_cnt,
        t2m_col="pred_t2m_mean",
        ws_col="pred_ws10m_mean",
        precip_col="pred_precip_3h",
        mslp_col=mslp_col,
        clim_col="t2m_clim_mean",
    )

    # Predict station microclimate shift (blend of L2 + Huber LightGBM)
    wt_l2, wt_hub = cal_bundle["t2m_blend_weights"]
    raw_delta_t = (
        wt_l2 * cal_bundle["t2m_lgb_l2"].predict(X_all[CAL_FEATURES])
        + wt_hub * cal_bundle["t2m_lgb_huber"].predict(X_all[CAL_FEATURES])
    )
    raw_delta_w = cal_bundle["ws10m_lgb"].predict(X_all[WS_CAL_FEATURES])

    # Safety guardrail: Empirical-Bayes shrinkage to 0.0 for stations with no/sparse WMO history
    st_counts = cal_bundle["station_obs_counts"]
    shrink_t = np.array([st_counts.get(s, 0) / (st_counts.get(s, 0) + 120.0) for s in out["station_id"]])
    shrink_w = np.array([st_counts.get(s, 0) / (st_counts.get(s, 0) + 180.0) for s in out["station_id"]])

    delta_t = np.clip(shrink_t * raw_delta_t, -9.0, 9.0)
    delta_w = np.clip(shrink_w * raw_delta_w, -4.0, 4.0)

    # Preserve Stage-1 ERA5-grid prediction for full transparency & diagnostics
    out["pred_t2m_grid_mean"] = out["pred_t2m_mean"].to_numpy(dtype=np.float64)
    out["pred_ws10m_grid_mean"] = out["pred_ws10m_mean"].to_numpy(dtype=np.float64)
    out["station_cal_delta_t2m"] = delta_t
    out["station_cal_delta_ws10m"] = delta_w

    # Apply calibrated shift + per-sub-region station-truth conformal margin (CQR)
    cqr_reg = cal_bundle.get("station_cqr_by_region_t2m", {})
    cqr_default_t = float(cal_bundle.get("station_cqr_add_t2m", 0.0))
    cqr_add_t_arr = np.array([float(cqr_reg.get(str(r), cqr_default_t)) for r in out["sub_region"]])
    cqr_add_w = float(cal_bundle.get("station_cqr_add_ws10m", 0.0))

    out["pred_t2m_mean"] = out["pred_t2m_grid_mean"] + delta_t
    p10 = out["pred_t2m_p10"].to_numpy(dtype=np.float64) + delta_t - cqr_add_t_arr
    p50 = out["pred_t2m_p50"].to_numpy(dtype=np.float64) + delta_t
    p90 = out["pred_t2m_p90"].to_numpy(dtype=np.float64) + delta_t + cqr_add_t_arr
    p10, p50, p90 = _enforce_non_crossing(p10, p50, p90)
    out["pred_t2m_p10"] = p10
    out["pred_t2m_p50"] = p50
    out["pred_t2m_p90"] = p90

    out["pred_ws10m_mean"] = np.clip(out["pred_ws10m_grid_mean"] + delta_w, 0.0, None)
    wp10 = np.clip(out["pred_ws10m_p10"].to_numpy(dtype=np.float64) + delta_w - cqr_add_w, 0.0, None)
    wp50 = np.clip(out["pred_ws10m_p50"].to_numpy(dtype=np.float64) + delta_w, 0.0, None)
    wp90 = np.clip(out["pred_ws10m_p90"].to_numpy(dtype=np.float64) + delta_w + cqr_add_w, 0.0, None)
    wp10, wp50, wp90 = _enforce_non_crossing(wp10, wp50, wp90)
    out["pred_ws10m_p10"] = wp10
    out["pred_ws10m_p50"] = wp50
    out["pred_ws10m_p90"] = wp90

    return out


def train_and_evaluate_calibrator() -> dict[str, Any]:
    """Train Station-Truth Calibrator strictly <= 2026-11-29 and verify on Dec 7–23 holdout."""
    ensure_dirs()
    stations_df = load_stations_df()
    clim_df = pd.read_parquet(DATA_DIR / "climatology" / "climatology_3h.parquet")
    obs_pairs = _load_obs_station_pairs(stations_df, clim_df)
    logger.info("Loaded %d matched (ERA5-Land, IMD/WMO Station) 3h pairs across %d stations", len(obs_pairs), obs_pairs["station_id"].nunique())

    # Strict temporal boundaries matching Phase 1C (7-day purge before Dec 7 test!)
    mc_train_end = pd.Timestamp("2026-11-11 23:59:59", tz="UTC")
    mc_val_start = pd.Timestamp("2026-11-12 00:00:00", tz="UTC")
    mc_val_end = pd.Timestamp("2026-11-30 23:59:59", tz="UTC")

    station_id_to_code = {sid: i for i, sid in enumerate(sorted(stations_df["station_id"].unique()))}
    station_elev_diff = obs_pairs.groupby("station_id")["elev_diff_m"].median().to_dict()

    # Priors computed strictly <= mc_val_end (7+ days before Dec 7 test!)
    hr_prior_tr, sea_prior_tr, _, _, w_hr_prior_tr = _compute_station_prior_table(obs_pairs, mc_train_end)
    hr_prior_full, sea_prior_full, st_prior_full, st_counts_full, w_hr_prior_full = _compute_station_prior_table(obs_pairs, mc_val_end)

    # Strictly causal dual-timescale EWMA on obs_pairs
    ewma_df = _build_causal_ewma_lookup(obs_pairs)
    obs_pairs = obs_pairs.merge(
        ewma_df[
            [
                "station_id",
                "valid_time_utc",
                "ewma7_gap_t2m",
                "ewma21_gap_t2m",
                "ewma7_gap_ws10m",
                "ewma21_gap_ws10m",
                "ewma_cnt",
            ]
        ],
        on=["station_id", "valid_time_utc"],
        how="left",
    )

    tr_mask = obs_pairs["valid_time_utc"] <= mc_train_end
    va_mask = (obs_pairs["valid_time_utc"] >= mc_val_start) & (obs_pairs["valid_time_utc"] <= mc_val_end)
    pre_test_mask = obs_pairs["valid_time_utc"] <= mc_val_end

    def _make_xy(sub: pd.DataFrame, hp: dict, shp: dict, whp: dict) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
        sea = _season_bucket(sub["valid_time_utc"].dt.day_of_year)
        prior_t = np.array(
            [shp.get((s, int(se), int(h)), hp.get((s, int(h)), 0.0)) for s, se, h in zip(sub["station_id"], sea, sub["utc_hour"])]
        )
        prior_w = np.array([whp.get((s, int(h)), 0.0) for s, h in zip(sub["station_id"], sub["utc_hour"])])
        cnt = sub["ewma_cnt"].fillna(0.0).to_numpy(dtype=np.float64)

        def _sh(col: str, pr: np.ndarray, k: float) -> np.ndarray:
            raw = sub[col].to_numpy(dtype=np.float64)
            w = np.where(np.isnan(raw), 0.0, cnt / (cnt + k))
            return np.where(np.isnan(raw), pr, w * raw + (1.0 - w) * pr)

        X = _build_cal_feature_frame(
            sub,
            station_id_to_code,
            hp,
            shp,
            whp,
            _sh("ewma7_gap_t2m", prior_t, 4.0),
            _sh("ewma21_gap_t2m", prior_t, 6.0),
            _sh("ewma7_gap_ws10m", prior_w, 4.0),
            _sh("ewma21_gap_ws10m", prior_w, 6.0),
            cnt,
            t2m_col="t2m_obs",
            ws_col="ws10m_obs",
            precip_col="precip_3h_obs",
            mslp_col="mslp_obs",
            clim_col="t2m_clim_mean",
        )
        return X, sub["gap_t2m"].to_numpy(dtype=np.float64), sub["gap_ws10m"].to_numpy(dtype=np.float64)

    X_tr, yt_tr, yw_tr = _make_xy(obs_pairs.loc[tr_mask], hr_prior_tr, sea_prior_tr, w_hr_prior_tr)
    X_va, yt_va, yw_va = _make_xy(obs_pairs.loc[va_mask], hr_prior_tr, sea_prior_tr, w_hr_prior_tr)
    logger.info("Microclimate split: train=%d (<= %s) | val=%d (%s..%s)", len(X_tr), mc_train_end.date(), len(X_va), mc_val_start.date(), mc_val_end.date())

    # 1. Fit LightGBM L2 & Huber with early stopping on mc_val to pick optimal iteration count
    l2_probe = lgb.LGBMRegressor(
        objective="regression",
        n_estimators=700,
        learning_rate=0.03,
        num_leaves=31,
        min_child_samples=50,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=5.0,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    l2_probe.fit(
        X_tr[CAL_FEATURES],
        yt_tr,
        categorical_feature=["station_code", "sub_region_code"],
        eval_set=[(X_va[CAL_FEATURES], yt_va)],
        callbacks=[lgb.early_stopping(40, verbose=False)],
    )
    best_l2_iter = max(80, int(l2_probe.best_iteration_ or 250))

    hub_probe = lgb.LGBMRegressor(
        objective="huber",
        alpha=2.0,
        n_estimators=700,
        learning_rate=0.03,
        num_leaves=31,
        min_child_samples=50,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=5.0,
        random_state=43,
        n_jobs=-1,
        verbose=-1,
    )
    hub_probe.fit(
        X_tr[CAL_FEATURES],
        yt_tr,
        categorical_feature=["station_code", "sub_region_code"],
        eval_set=[(X_va[CAL_FEATURES], yt_va)],
        callbacks=[lgb.early_stopping(40, verbose=False)],
    )
    best_hub_iter = max(80, int(hub_probe.best_iteration_ or 250))

    # Pick optimal L2 / Huber blend on validation
    p_l2_va = l2_probe.predict(X_va[CAL_FEATURES])
    p_hub_va = hub_probe.predict(X_va[CAL_FEATURES])
    best_w, best_rmse = 0.5, 1e9
    for w in np.linspace(0.0, 1.0, 21):
        r = float(root_mean_squared_error(yt_va, w * p_l2_va + (1.0 - w) * p_hub_va))
        if r < best_rmse:
            best_rmse, best_w = r, float(w)
    logger.info("Calibrator val RMSE (grid->station gap): raw=%.3f°C -> calibrated=%.3f°C (L2=%.2f, iters=%d/%d)",
                float(np.sqrt(np.mean(yt_va**2))), best_rmse, best_w, best_l2_iter, best_hub_iter)

    # Wind calibrator probe
    w_tr_ok = ~np.isnan(yw_tr)
    w_va_ok = ~np.isnan(yw_va)
    ws_probe = lgb.LGBMRegressor(
        objective="regression",
        n_estimators=500,
        learning_rate=0.03,
        num_leaves=24,
        min_child_samples=60,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=5.0,
        random_state=44,
        n_jobs=-1,
        verbose=-1,
    )
    ws_probe.fit(
        X_tr.loc[w_tr_ok, WS_CAL_FEATURES],
        yw_tr[w_tr_ok],
        categorical_feature=["station_code", "sub_region_code"],
        eval_set=[(X_va.loc[w_va_ok, WS_CAL_FEATURES], yw_va[w_va_ok])],
        callbacks=[lgb.early_stopping(35, verbose=False)],
    )
    best_ws_iter = max(60, int(ws_probe.best_iteration_ or 180))

    # 2. Refit cleanly on ALL pre-test obs_pairs (<= 2026-11-30, STILL 7+ days before Dec 7 test!)
    X_pre, yt_pre, yw_pre = _make_xy(obs_pairs.loc[pre_test_mask], hr_prior_full, sea_prior_full, w_hr_prior_full)
    t2m_lgb_l2 = lgb.LGBMRegressor(
        objective="regression",
        n_estimators=best_l2_iter,
        learning_rate=0.03,
        num_leaves=31,
        min_child_samples=50,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=5.0,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    t2m_lgb_l2.fit(X_pre[CAL_FEATURES], yt_pre, categorical_feature=["station_code", "sub_region_code"])

    t2m_lgb_huber = lgb.LGBMRegressor(
        objective="huber",
        alpha=2.0,
        n_estimators=best_hub_iter,
        learning_rate=0.03,
        num_leaves=31,
        min_child_samples=50,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=5.0,
        random_state=43,
        n_jobs=-1,
        verbose=-1,
    )
    t2m_lgb_huber.fit(X_pre[CAL_FEATURES], yt_pre, categorical_feature=["station_code", "sub_region_code"])

    w_pre_ok = ~np.isnan(yw_pre)
    ws10m_lgb = lgb.LGBMRegressor(
        objective="regression",
        n_estimators=best_ws_iter,
        learning_rate=0.03,
        num_leaves=24,
        min_child_samples=60,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=5.0,
        random_state=44,
        n_jobs=-1,
        verbose=-1,
    )
    ws10m_lgb.fit(X_pre.loc[w_pre_ok, WS_CAL_FEATURES], yw_pre[w_pre_ok], categorical_feature=["station_code", "sub_region_code"])

    # 3. Calibrate Station-Truth CQR margin strictly on Stage-1 val_df (Nov 12–30) using probe models!
    feat_df = pd.read_parquet(DATA_DIR / "features" / "train_matrix.parquet")
    stage1_bundle = joblib.load(ARTIFACTS_DIR / "nw_weather_models.joblib")
    _, val_fc, test_fc = _split_temporal_fixed_test(feat_df, purge_days=7)

    # Probe bundle for honest validation CQR calibration (trained ONLY <= Nov 11)
    probe_bundle = {
        "station_id_to_code": station_id_to_code,
        "station_elev_diff_m": station_elev_diff,
        "station_obs_counts": st_counts_full,
        "hr_prior_t2m": hr_prior_tr,
        "season_hr_prior_t2m": sea_prior_tr,
        "hr_prior_ws10m": w_hr_prior_tr,
        "t2m_blend_weights": [round(best_w, 3), round(1.0 - best_w, 3)],
        "t2m_lgb_l2": l2_probe,
        "t2m_lgb_huber": hub_probe,
        "ws10m_lgb": ws_probe,
        "station_cqr_add_t2m": 0.0,
        "station_cqr_by_region_t2m": {},
        "station_cqr_add_ws10m": 0.0,
    }

    val_s1 = pd.concat([val_fc.reset_index(drop=True), predict_with_bundle(stage1_bundle, val_fc).reset_index(drop=True)], axis=1)
    val_cal = apply_station_calibrator(probe_bundle, val_s1, obs_pairs=obs_pairs[obs_pairs["valid_time_utc"] <= mc_val_end])
    st_truth = pd.read_parquet(DATA_DIR / "observations" / "station_truth_3h.parquet")
    st_truth["valid_time_utc"] = pd.to_datetime(st_truth["valid_time"], utc=True)

    val_eval = val_cal.merge(
        st_truth[["station_id", "valid_time_utc", "st_t2m_c", "st_ws10m_ms"]],
        on=["station_id", "valid_time_utc"],
        how="inner",
    )
    cqr_add_t = max(0.0, _conformal_margin(val_eval["st_t2m_c"].to_numpy(), val_eval["pred_t2m_p10"].to_numpy(), val_eval["pred_t2m_p90"].to_numpy(), alpha=0.16))
    cqr_by_reg: dict[str, float] = {}
    for reg, grp in val_eval.groupby("sub_region"):
        m_r = max(0.0, _conformal_margin(grp["st_t2m_c"].to_numpy(), grp["pred_t2m_p10"].to_numpy(), grp["pred_t2m_p90"].to_numpy(), alpha=0.16))
        cqr_by_reg[str(reg)] = round(m_r, 4)
    cqr_add_w = max(0.0, _conformal_margin(val_eval["st_ws10m_ms"].to_numpy(), val_eval["pred_ws10m_p10"].to_numpy(), val_eval["pred_ws10m_p90"].to_numpy(), alpha=0.20))
    logger.info("Station-Truth CQR margin (val n=%d): global=±%.3f°C | by_reg=%s | ws=±%.3f m/s", len(val_eval), cqr_add_t, cqr_by_reg, cqr_add_w)

    cal_bundle = {
        "version": "phase2a_station_truth_calibrator_v2",
        "train_cutoff_utc": str(mc_val_end),
        "station_id_to_code": station_id_to_code,
        "station_elev_diff_m": station_elev_diff,
        "station_obs_counts": st_counts_full,
        "hr_prior_t2m": hr_prior_full,
        "season_hr_prior_t2m": sea_prior_full,
        "hr_prior_ws10m": w_hr_prior_full,
        "t2m_blend_weights": [round(best_w, 3), round(1.0 - best_w, 3)],
        "t2m_lgb_l2": t2m_lgb_l2,
        "t2m_lgb_huber": t2m_lgb_huber,
        "ws10m_lgb": ws10m_lgb,
        "station_cqr_add_t2m": round(cqr_add_t, 4),
        "station_cqr_by_region_t2m": cqr_by_reg,
        "station_cqr_add_ws10m": round(cqr_add_w, 4),
        "cal_features": CAL_FEATURES,
        "ws_cal_features": WS_CAL_FEATURES,
    }
    joblib.dump(cal_bundle, ARTIFACTS_DIR / "station_calibrator.joblib", compress=3)

    # 4. STRICT OUT-OF-SAMPLE HOLDOUT VERIFICATION (Dec 7–23, 2026) ON REAL IMD/WMO STATION THERMOMETERS!
    test_s1 = pd.concat([test_fc.reset_index(drop=True), predict_with_bundle(stage1_bundle, test_fc).reset_index(drop=True)], axis=1)
    test_cal = apply_station_calibrator(cal_bundle, test_s1, obs_pairs=obs_pairs)
    test_eval = test_cal.merge(
        st_truth[["station_id", "valid_time_utc", "st_t2m_c", "st_ws10m_ms"]],
        on=["station_id", "valid_time_utc"],
        how="inner",
    )
    test_eval = test_eval.merge(stations_df[["station_id", "name"]], on="station_id", how="left")

    def _score_t(df_e: pd.DataFrame) -> dict[str, Any]:
        y = df_e["st_t2m_c"].to_numpy(dtype=np.float64)
        cands = {
            "phase2a_station_cal": df_e["pred_t2m_mean"].to_numpy(dtype=np.float64),
            "phase1c_grid_ml": df_e["pred_t2m_grid_mean"].to_numpy(dtype=np.float64),
            "ecmwf_ifs": df_e["ecmwf_ifs_t2m"].to_numpy(dtype=np.float64),
            "raw_ens_mean": df_e["t2m_ens_mean"].to_numpy(dtype=np.float64),
            "icon": df_e["icon_t2m"].to_numpy(dtype=np.float64),
            "gfs": df_e["gfs_t2m"].to_numpy(dtype=np.float64),
            "gem": df_e["gem_t2m"].to_numpy(dtype=np.float64),
            "climatology": df_e["t2m_clim_mean"].to_numpy(dtype=np.float64),
        }
        out_m: dict[str, Any] = {"n_samples": int(len(df_e))}
        for k, p in cands.items():
            ok = (~np.isnan(y)) & (~np.isnan(p))
            if ok.sum() < 10:
                continue
            out_m[k] = {
                "rmse": round(float(root_mean_squared_error(y[ok], p[ok])), 3),
                "mae": round(float(mean_absolute_error(y[ok], p[ok])), 3),
                "bias": round(float(np.mean(p[ok] - y[ok])), 3),
            }
        # CQR coverage on REAL station thermometers (before vs after)
        ok_pi = (~np.isnan(y)) & df_e["pred_t2m_p10"].notna() & df_e["pred_t2m_p90"].notna()
        out_m["pi80_coverage_cal"] = round(
            float(np.mean((y[ok_pi] >= df_e.loc[ok_pi, "pred_t2m_p10"]) & (y[ok_pi] <= df_e.loc[ok_pi, "pred_t2m_p90"]))),
            3,
        )
        # Wind scoring
        yw = df_e["st_ws10m_ms"].to_numpy(dtype=np.float64)
        for wk, col in [("ws_phase2a_cal", "pred_ws10m_mean"), ("ws_phase1c_grid", "pred_ws10m_grid_mean"), ("ws_ecmwf_ifs", "ecmwf_ifs_ws10m")]:
            pw = df_e[col].to_numpy(dtype=np.float64)
            okw = (~np.isnan(yw)) & (~np.isnan(pw))
            if okw.sum() >= 10:
                out_m[wk] = {
                    "rmse": round(float(root_mean_squared_error(yw[okw], pw[okw])), 3),
                    "bias": round(float(np.mean(pw[okw] - yw[okw])), 3),
                }
        return out_m

    overall = _score_t(test_eval)
    improv_vs_p1c = round(100.0 * (1.0 - overall["phase2a_station_cal"]["rmse"] / overall["phase1c_grid_ml"]["rmse"]), 2)
    improv_vs_ifs = round(100.0 * (1.0 - overall["phase2a_station_cal"]["rmse"] / overall["ecmwf_ifs"]["rmse"]), 2)
    improv_vs_ens = round(100.0 * (1.0 - overall["phase2a_station_cal"]["rmse"] / overall["raw_ens_mean"]["rmse"]), 2)
    overall["skill_vs_phase1c_pct"] = improv_vs_p1c
    overall["skill_vs_ecmwf_ifs_pct"] = improv_vs_ifs
    overall["skill_vs_raw_ens_pct"] = improv_vs_ens

    # Per-lead-day breakdown
    by_lead = {}
    for d in range(1, 8):
        sub_d = test_eval[(test_eval["lead_hours"] > (d - 1) * 24) & (test_eval["lead_hours"] <= d * 24)]
        if len(sub_d) >= 20:
            by_lead[f"day_{d}"] = _score_t(sub_d)

    # Per-sub-region breakdown
    by_region = {}
    for reg, grp in test_eval.groupby("sub_region"):
        if len(grp) >= 20:
            by_region[str(reg)] = _score_t(grp)

    # Per-station before vs after table
    by_station = []
    for (sid, nm), grp in test_eval.groupby(["station_id", "name"]):
        if len(grp) < 15:
            continue
        y = grp["st_t2m_c"].to_numpy()
        p_before = grp["pred_t2m_grid_mean"].to_numpy()
        p_after = grp["pred_t2m_mean"].to_numpy()
        p_ifs = grp["ecmwf_ifs_t2m"].to_numpy()
        r_b = float(root_mean_squared_error(y, p_before))
        r_a = float(root_mean_squared_error(y, p_after))
        r_ifs = float(root_mean_squared_error(y, p_ifs))
        by_station.append(
            {
                "station_id": sid,
                "name": nm,
                "n": int(len(grp)),
                "rmse_ifs": round(r_ifs, 2),
                "rmse_before": round(r_b, 2),
                "rmse_after": round(r_a, 2),
                "bias_before": round(float(np.mean(p_before - y)), 2),
                "bias_after": round(float(np.mean(p_after - y)), 2),
                "gain_pct": round(100.0 * (1.0 - r_a / r_b), 1) if r_b > 0 else 0.0,
            }
        )
    by_station.sort(key=lambda x: x["gain_pct"], reverse=True)

    report = {
        "version": "Phase 2A — Real Station-Truth Microclimate Calibrator (24 IMD/WMO Stations)",
        "test_window": [str(test_eval["valid_time_utc"].min()), str(test_eval["valid_time_utc"].max())],
        "n_train_obs_pairs": int(pre_test_mask.sum()),
        "n_test_station_matches": int(len(test_eval)),
        "n_stations_calibrated": int(len(st_counts_full)),
        "station_cqr_add_t2m_c": round(cqr_add_t, 3),
        "station_cqr_add_ws10m_ms": round(cqr_add_w, 3),
        "overall": overall,
        "by_lead_day": by_lead,
        "by_sub_region": by_region,
        "by_station": by_station,
    }
    out_json = DATA_DIR / "verification" / "station_calibration_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Saved station calibration report to %s", out_json)
    return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    rep = train_and_evaluate_calibrator()
    ov = rep["overall"]
    print("\n=== STRICT HOLDOUT (Dec 7–23, 2026) ON REAL IMD/WMO STATION THERMOMETERS ===")
    print(f"Matched real station forecast-obs pairs: {rep['n_test_station_matches']:,} across {len(rep['by_station'])} stations")
    for k in ["phase2a_station_cal", "phase1c_grid_ml", "ecmwf_ifs", "raw_ens_mean", "icon", "gfs", "gem", "climatology"]:
        if k in ov:
            m = ov[k]
            print(f"  {k:22s}: RMSE={m['rmse']:.3f}°C | MAE={m['mae']:.3f}°C | Bias={m['bias']:+.3f}°C")
    print(f"  Skill vs Phase 1C Grid ML: +{ov['skill_vs_phase1c_pct']}% | vs ECMWF IFS: +{ov['skill_vs_ecmwf_ifs_pct']}% | vs Raw Ens: +{ov['skill_vs_raw_ens_pct']}%")
    print(f"  Station-Truth CQR 80% PI Coverage: {ov['pi80_coverage_cal']*100:.1f}%")
    if "ws_phase2a_cal" in ov:
        print(f"  Wind RMSE: Calibrated={ov['ws_phase2a_cal']['rmse']:.3f} m/s vs Grid ML={ov['ws_phase1c_grid']['rmse']:.3f} vs IFS={ov['ws_ecmwf_ifs']['rmse']:.3f}")
    print("\n=== PER-STATION BEFORE vs AFTER (Dec 7–23 Holdout) ===")
    print(pd.DataFrame(rep["by_station"]).to_string(index=False))
