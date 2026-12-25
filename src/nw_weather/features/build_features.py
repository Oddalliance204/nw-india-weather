"""Zero-leakage feature engineering (Phase 1B) for NW India 3-hourly 7-day multi-model forecasting.

Includes:
  - Multi-model surface predictors + ensemble stats + inter-model disagreement
  - Forecast-internal temporal tendencies (pressure drops, diurnal slopes, 6h/12h/24h rain sums)
  - 15-30 yr ERA5-Land 3-hourly climatology & standardized z-score anomalies
  - NW India regional synoptic gradients (West-East WD pressure trough, North-South cold advection)
  - 3-Nearest-Station spatial neighborhood max/mean precip (fixes storm-track double-penalty)
  - Strictly causal diurnally-matched per-model EWMA online bias (obs <= init_time_utc - 3h)
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from nw_weather.config import load_stations_df

logger = logging.getLogger(__name__)

CORE_ARCHIVE_MODELS = ["ecmwf_ifs", "gfs", "icon", "gem"]
ALL_POSSIBLE_MODELS = ["ecmwf_ifs", "ecmwf_aifs", "gfs", "icon", "gem"]
PER_MODEL_VARS = ["t2m", "precip_3h", "ws10m", "u10", "v10", "td2m", "rh2m", "mslp", "cloud", "swrad"]
ENSEMBLE_VARS = ["t2m", "precip_3h", "ws10m", "u10", "v10", "td2m", "rh2m", "mslp", "cloud", "swrad"]


def _month_to_season(month: pd.Series) -> pd.Series:
    return np.select(
        [month.isin([12, 1, 2]), month.isin([3, 4, 5]), month.isin([6, 7, 8, 9])],
        [0, 1, 2],
        default=3,
    )


def _add_uv_components(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "ws10m" in df.columns and "wd10m" in df.columns:
        rad = np.deg2rad(df["wd10m"].astype(float))
        df["u10"] = -df["ws10m"].astype(float) * np.sin(rad)
        df["v10"] = -df["ws10m"].astype(float) * np.cos(rad)
    else:
        df["u10"] = np.nan
        df["v10"] = np.nan
    return df


def _compute_neighbor_map(stations_df: pd.DataFrame, k: int = 3) -> dict[str, list[str]]:
    """Precompute each station's k geographically nearest NW India neighbor station_ids."""
    coords = np.deg2rad(stations_df[["lat", "lon"]].to_numpy(dtype=np.float64))
    ids = stations_df["station_id"].tolist()
    nbr_map: dict[str, list[str]] = {}
    for i, sid in enumerate(ids):
        dlat = coords[:, 0] - coords[i, 0]
        dlon = coords[:, 1] - coords[i, 1]
        a = np.sin(dlat / 2) ** 2 + np.cos(coords[i, 0]) * np.cos(coords[:, 0]) * np.sin(dlon / 2) ** 2
        dist = 2 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
        order = np.argsort(dist)
        nbr_map[sid] = [ids[j] for j in order[: min(k + 1, len(ids))]]
    return nbr_map


def _add_regional_synoptic_and_neighbor_features(wide: pd.DataFrame, stations_df: pd.DataFrame) -> pd.DataFrame:
    """Compute zero-leakage NW India synoptic gradients & 3-nearest-station spatial precip features."""
    # Only depends on forecast values at the exact same (init_time_utc, lead_hours) across stations
    if wide["station_id"].nunique() < 2:
        zeros = pd.DataFrame(
            {
                "nw_mslp_mean": wide["mslp_ens_mean"],
                "nw_mslp_min": wide["mslp_ens_mean"],
                "nw_mslp_west_minus_east": 0.0,
                "nw_t2m_north_minus_south": 0.0,
                "nw_frac_stations_rain": (wide["precip_3h_ens_mean"] >= 0.1).astype(float),
                "mslp_local_anom_vs_nw": 0.0,
                "nbr_precip_3h_max": wide["precip_3h_ens_mean"],
                "nbr_precip_3h_mean": wide["precip_3h_ens_mean"],
                "nbr_frac_rain_max": wide["frac_models_rain_0p1"],
                "nbr_t2m_diff": 0.0,
            },
            index=wide.index,
        )
        return pd.concat([wide, zeros], axis=1)

    syn_src = wide[["station_id", "init_time_utc", "lead_hours", "lat", "lon", "mslp_ens_mean", "t2m_ens_mean", "precip_3h_ens_mean", "frac_models_rain_0p1"]].copy()
    syn_src["is_west"] = syn_src["lon"] < 74.5
    syn_src["is_east"] = syn_src["lon"] > 77.5
    syn_src["is_north"] = syn_src["lat"] > 31.0
    syn_src["is_south"] = syn_src["lat"] < 27.0
    syn_src["is_rain"] = (syn_src["precip_3h_ens_mean"] >= 0.1).astype(float)

    g_key = ["init_time_utc", "lead_hours"]
    reg = syn_src.groupby(g_key, as_index=False).agg(
        nw_mslp_mean=("mslp_ens_mean", "mean"),
        nw_mslp_min=("mslp_ens_mean", "min"),
        nw_frac_stations_rain=("is_rain", "mean"),
    )
    w_mslp = syn_src[syn_src["is_west"]].groupby(g_key)["mslp_ens_mean"].mean().rename("w_mslp")
    e_mslp = syn_src[syn_src["is_east"]].groupby(g_key)["mslp_ens_mean"].mean().rename("e_mslp")
    n_t2m = syn_src[syn_src["is_north"]].groupby(g_key)["t2m_ens_mean"].mean().rename("n_t2m")
    s_t2m = syn_src[syn_src["is_south"]].groupby(g_key)["t2m_ens_mean"].mean().rename("s_t2m")
    reg = reg.merge(w_mslp, on=g_key, how="left").merge(e_mslp, on=g_key, how="left")
    reg = reg.merge(n_t2m, on=g_key, how="left").merge(s_t2m, on=g_key, how="left")
    reg["nw_mslp_west_minus_east"] = reg["w_mslp"] - reg["e_mslp"]
    reg["nw_t2m_north_minus_south"] = reg["n_t2m"] - reg["s_t2m"]
    reg = reg.drop(columns=["w_mslp", "e_mslp", "n_t2m", "s_t2m"])

    wide = wide.merge(reg, on=g_key, how="left")

    # Vectorized 3-nearest-station neighborhood lookup via pivoted station matrices
    nbr_map = _compute_neighbor_map(stations_df, k=3)
    p_piv = wide.pivot_table(index=g_key, columns="station_id", values="precip_3h_ens_mean", aggfunc="first")
    f_piv = wide.pivot_table(index=g_key, columns="station_id", values="frac_models_rain_0p1", aggfunc="first")
    t_piv = wide.pivot_table(index=g_key, columns="station_id", values="t2m_ens_mean", aggfunc="first")

    nbr_p_max = pd.DataFrame(index=p_piv.index, columns=p_piv.columns, dtype=np.float64)
    nbr_p_mean = pd.DataFrame(index=p_piv.index, columns=p_piv.columns, dtype=np.float64)
    nbr_f_max = pd.DataFrame(index=f_piv.index, columns=f_piv.columns, dtype=np.float64)
    nbr_t_mean = pd.DataFrame(index=t_piv.index, columns=t_piv.columns, dtype=np.float64)

    avail_cols = set(p_piv.columns)
    for sid in p_piv.columns:
        nbrs = [n for n in nbr_map.get(sid, [sid]) if n in avail_cols]
        nbr_p_max[sid] = p_piv[nbrs].max(axis=1)
        nbr_p_mean[sid] = p_piv[nbrs].mean(axis=1)
        nbr_f_max[sid] = f_piv[nbrs].max(axis=1)
        nbr_t_mean[sid] = t_piv[nbrs].mean(axis=1)

    nbr_df = pd.concat(
        [
            nbr_p_max.stack().rename("nbr_precip_3h_max"),
            nbr_p_mean.stack().rename("nbr_precip_3h_mean"),
            nbr_f_max.stack().rename("nbr_frac_rain_max"),
            nbr_t_mean.stack().rename("nbr_t2m_mean"),
        ],
        axis=1,
    ).reset_index()

    wide = wide.merge(nbr_df, on=["init_time_utc", "lead_hours", "station_id"], how="left")
    extra = pd.DataFrame(
        {
            "mslp_local_anom_vs_nw": wide["mslp_ens_mean"] - wide["nw_mslp_mean"],
            "nbr_t2m_diff": wide["t2m_ens_mean"] - wide["nbr_t2m_mean"],
        },
        index=wide.index,
    )
    wide = pd.concat([wide.drop(columns=["nbr_t2m_mean"]), extra], axis=1)
    return wide


def _compute_recent_obs_context(
    obs_df: pd.DataFrame | None,
    clim_df: pd.DataFrame,
    init_times: pd.DataFrame,
) -> pd.DataFrame:
    """Compute strictly causal (zero-leakage) recent observed anomaly features before each init_time_utc."""
    if obs_df is None or obs_df.empty:
        out = init_times[["station_id", "init_time_utc"]].drop_duplicates().copy()
        for col in [
            "recent_24h_t2m_anom",
            "recent_72h_t2m_anom",
            "recent_72h_ws10m_anom",
            "recent_72h_precip_sum",
            "recent_24h_rh_mean",
        ]:
            out[col] = np.nan
        return out

    obs = obs_df.copy()
    obs["valid_time_utc"] = pd.to_datetime(obs["valid_time_utc"], utc=True)
    obs["day_of_year"] = obs["valid_time_utc"].dt.dayofyear
    obs["utc_hour"] = obs["valid_time_utc"].dt.hour

    obs = obs.merge(
        clim_df[["station_id", "day_of_year", "utc_hour", "t2m_clim_mean", "ws10m_clim_mean"]],
        on=["station_id", "day_of_year", "utc_hour"],
        how="left",
    )
    obs["obs_t2m_anom"] = obs["t2m_obs"] - obs["t2m_clim_mean"]
    obs["obs_ws10m_anom"] = obs["ws10m_obs"] - obs["ws10m_clim_mean"]
    obs = obs.sort_values(["station_id", "valid_time_utc"])

    grp = obs.groupby("station_id", sort=False)
    obs["recent_24h_t2m_anom"] = grp["obs_t2m_anom"].transform(lambda s: s.rolling(8, min_periods=2).mean())
    obs["recent_72h_t2m_anom"] = grp["obs_t2m_anom"].transform(lambda s: s.rolling(24, min_periods=4).mean())
    obs["recent_72h_ws10m_anom"] = grp["obs_ws10m_anom"].transform(lambda s: s.rolling(24, min_periods=4).mean())
    obs["recent_72h_precip_sum"] = grp["precip_3h_obs"].transform(lambda s: s.rolling(24, min_periods=4).sum())
    obs["recent_24h_rh_mean"] = (
        grp["rh2m_obs"].transform(lambda s: s.rolling(8, min_periods=2).mean())
        if "rh2m_obs" in obs.columns
        else np.nan
    )

    obs["avail_at_utc"] = obs["valid_time_utc"] + pd.Timedelta(hours=3)
    obs_cols = [
        "station_id",
        "avail_at_utc",
        "recent_24h_t2m_anom",
        "recent_72h_t2m_anom",
        "recent_72h_ws10m_anom",
        "recent_72h_precip_sum",
        "recent_24h_rh_mean",
    ]
    obs_small = obs[obs_cols].dropna(subset=["avail_at_utc"]).sort_values("avail_at_utc")

    keys = init_times[["station_id", "init_time_utc"]].drop_duplicates().copy()
    keys["init_time_utc"] = pd.to_datetime(keys["init_time_utc"], utc=True)
    keys = keys.sort_values("init_time_utc")

    merged = pd.merge_asof(
        keys,
        obs_small,
        left_on="init_time_utc",
        right_on="avail_at_utc",
        by="station_id",
        direction="backward",
        tolerance=pd.Timedelta(hours=48),
    )
    return merged.drop(columns=["avail_at_utc"])


def _compute_diurnal_online_model_bias(
    forecasts_long: pd.DataFrame,
    obs_df: pd.DataFrame | None,
    query_keys: pd.DataFrame,
    history_forecasts_long: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Strictly causal diurnally-matched EWMA per-model bias (fcst - obs) prior to init_time_utc.

    Uses only Day-1/past forecast-observation pairs with valid_time_utc <= init_time_utc - 3h,
    grouped by (station_id, utc_hour) so morning fog bias does not distort afternoon max bias.
    """
    bias_cols = [
        "ens_diurnal_t2m_bias",
        "ens_diurnal_ws10m_bias",
        "ecmwf_ifs_diurnal_t2m_bias",
        "gfs_diurnal_t2m_bias",
        "icon_diurnal_t2m_bias",
        "gem_diurnal_t2m_bias",
    ]
    keys = query_keys[["station_id", "init_time_utc", "utc_hour"]].drop_duplicates().copy()
    keys["init_time_utc"] = pd.to_datetime(keys["init_time_utc"], utc=True)

    if obs_df is None or obs_df.empty:
        for c in bias_cols:
            keys[c] = np.nan
        return keys

    src = forecasts_long if history_forecasts_long is None else pd.concat([history_forecasts_long, forecasts_long], ignore_index=True)
    src = src.copy()
    src["valid_time_utc"] = pd.to_datetime(src["valid_time_utc"], utc=True)
    # Keep short-range / past forecast runs (lead <= 24h) as the bias verification stream
    src = src[src["lead_hours"] <= 24].drop_duplicates(subset=["station_id", "valid_time_utc", "model"], keep="last")
    if src.empty:
        for c in bias_cols:
            keys[c] = np.nan
        return keys

    piv_t = src.pivot(index=["station_id", "valid_time_utc"], columns="model", values="t2m").reset_index()
    piv_w = src.pivot(index=["station_id", "valid_time_utc"], columns="model", values="ws10m").reset_index()

    obs_sub = obs_df[["station_id", "valid_time_utc", "t2m_obs", "ws10m_obs"]].copy()
    obs_sub["valid_time_utc"] = pd.to_datetime(obs_sub["valid_time_utc"], utc=True)
    err = piv_t.merge(obs_sub, on=["station_id", "valid_time_utc"], how="inner")
    if err.empty:
        for c in bias_cols:
            keys[c] = np.nan
        return keys

    avail_m = [m for m in CORE_ARCHIVE_MODELS if m in err.columns]
    if not avail_m:
        for c in bias_cols:
            keys[c] = np.nan
        return keys

    # Merge wind ensemble mean
    w_cols = [m for m in CORE_ARCHIVE_MODELS if m in piv_w.columns]
    piv_w["ws_em"] = piv_w[w_cols].mean(axis=1)
    err = err.merge(piv_w[["station_id", "valid_time_utc", "ws_em"]], on=["station_id", "valid_time_utc"], how="left")

    err["utc_hour"] = err["valid_time_utc"].dt.hour
    err["ens_t2m_err"] = err[avail_m].mean(axis=1) - err["t2m_obs"]
    err["ens_ws10m_err"] = err["ws_em"] - err["ws10m_obs"]
    for m in CORE_ARCHIVE_MODELS:
        err[f"{m}_t2m_err"] = (err[m] - err["t2m_obs"]) if m in err.columns else np.nan

    err = err.sort_values(["station_id", "utc_hour", "valid_time_utc"])
    g = err.groupby(["station_id", "utc_hour"], sort=False)
    err["ens_diurnal_t2m_bias"] = g["ens_t2m_err"].transform(lambda s: s.ewm(span=7, min_periods=2).mean())
    err["ens_diurnal_ws10m_bias"] = g["ens_ws10m_err"].transform(lambda s: s.ewm(span=7, min_periods=2).mean())
    for m in CORE_ARCHIVE_MODELS:
        err[f"{m}_diurnal_t2m_bias"] = g[f"{m}_t2m_err"].transform(lambda s: s.ewm(span=7, min_periods=2).mean())

    # Strict causality: available only 3h after valid_time_utc (so obs_time <= init_time_utc - 3h)
    err["avail_at_utc"] = err["valid_time_utc"] + pd.Timedelta(hours=3)
    err_small = err[["station_id", "utc_hour", "avail_at_utc"] + bias_cols].sort_values("avail_at_utc")

    keys_sorted = keys.sort_values("init_time_utc")
    merged = pd.merge_asof(
        keys_sorted,
        err_small,
        left_on="init_time_utc",
        right_on="avail_at_utc",
        by=["station_id", "utc_hour"],
        direction="backward",
        tolerance=pd.Timedelta(days=14),
    )
    return merged.drop(columns=["avail_at_utc"])


def build_feature_matrix(
    forecasts_long: pd.DataFrame,
    clim_df: pd.DataFrame,
    obs_df: pd.DataFrame | None = None,
    stations_df: pd.DataFrame | None = None,
    include_targets: bool = True,
    history_forecasts_long: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Pivot multi-model forecasts into a rich, zero-leakage feature matrix."""
    if stations_df is None:
        stations_df = load_stations_df()

    fc = forecasts_long.copy()
    fc["init_time_utc"] = pd.to_datetime(fc["init_time_utc"], utc=True)
    fc["valid_time_utc"] = pd.to_datetime(fc["valid_time_utc"], utc=True)
    fc_horizon = fc[(fc["lead_hours"] >= 3) & (fc["lead_hours"] <= 168)].copy()
    fc_horizon = _add_uv_components(fc_horizon)
    fc_horizon = fc_horizon.drop_duplicates(subset=["station_id", "init_time_utc", "lead_hours", "model"])

    model_elev = (
        fc_horizon.groupby("station_id")["model_elev_m"].mean().rename("mean_model_elev_m").reset_index()
        if "model_elev_m" in fc_horizon.columns
        else pd.DataFrame({"station_id": stations_df["station_id"], "mean_model_elev_m": np.nan})
    )

    avail_models = [m for m in ALL_POSSIBLE_MODELS if m in fc_horizon["model"].unique()]
    avail_vars = [v for v in PER_MODEL_VARS if v in fc_horizon.columns]

    wide = fc_horizon.pivot(
        index=["station_id", "init_time_utc", "lead_hours", "valid_time_utc"],
        columns="model",
        values=avail_vars,
    )
    wide.columns = [f"{m}_{v}" for v, m in wide.columns]
    wide = wide.reset_index()

    missing_cols = {
        f"{m}_{v}": np.nan
        for m in CORE_ARCHIVE_MODELS
        for v in PER_MODEL_VARS
        if f"{m}_{v}" not in wide.columns
    }
    if missing_cols:
        wide = pd.concat([wide, pd.DataFrame(missing_cols, index=wide.index)], axis=1)

    ens_dict: dict[str, np.ndarray | pd.Series] = {}
    for v in ENSEMBLE_VARS:
        cols = [f"{m}_{v}" for m in avail_models if f"{m}_{v}" in wide.columns]
        mat = wide[cols].to_numpy(dtype=np.float64)
        n_valid = np.sum(~np.isnan(mat), axis=1)
        has_any = n_valid > 0
        ens_mean = np.full(len(wide), np.nan, dtype=np.float64)
        ens_med = np.full(len(wide), np.nan, dtype=np.float64)
        ens_std = np.full(len(wide), np.nan, dtype=np.float64)
        ens_min = np.full(len(wide), np.nan, dtype=np.float64)
        ens_max = np.full(len(wide), np.nan, dtype=np.float64)
        if np.any(has_any):
            sub_m = mat[has_any]
            ens_mean[has_any] = np.nanmean(sub_m, axis=1)
            ens_med[has_any] = np.nanmedian(sub_m, axis=1)
            ens_std[has_any] = np.nanstd(sub_m, axis=1)
            ens_min[has_any] = np.nanmin(sub_m, axis=1)
            ens_max[has_any] = np.nanmax(sub_m, axis=1)
        ens_dict[f"{v}_ens_mean"] = ens_mean
        ens_dict[f"{v}_ens_median"] = ens_med
        ens_dict[f"{v}_ens_std"] = ens_std
        ens_dict[f"{v}_ens_min"] = ens_min
        ens_dict[f"{v}_ens_max"] = ens_max
        ens_dict[f"{v}_ens_range"] = ens_max - ens_min

    t2m_cols = [f"{m}_t2m" for m in avail_models if f"{m}_t2m" in wide.columns]
    ens_dict["n_models_avail"] = wide[t2m_cols].notna().sum(axis=1).astype(np.float32)

    p_cols = [f"{m}_precip_3h" for m in avail_models if f"{m}_precip_3h" in wide.columns]
    p_mat = wide[p_cols].to_numpy(dtype=np.float64)
    p_valid = np.sum(~np.isnan(p_mat), axis=1).clip(min=1)
    ens_dict["frac_models_rain_0p1"] = np.sum(np.nan_to_num(p_mat, nan=-1.0) >= 0.1, axis=1) / p_valid
    ens_dict["frac_models_rain_1p0"] = np.sum(np.nan_to_num(p_mat, nan=-1.0) >= 1.0, axis=1) / p_valid
    ens_dict["frac_models_rain_5p0"] = np.sum(np.nan_to_num(p_mat, nan=-1.0) >= 5.0, axis=1) / p_valid

    ens_dict["ifs_minus_gfs_t2m"] = wide["ecmwf_ifs_t2m"] - wide["gfs_t2m"]
    ens_dict["icon_minus_gfs_t2m"] = wide["icon_t2m"] - wide["gfs_t2m"]
    ens_dict["ifs_minus_icon_t2m"] = wide["ecmwf_ifs_t2m"] - wide["icon_t2m"]
    ens_dict["ifs_minus_gem_t2m"] = wide["ecmwf_ifs_t2m"] - wide["gem_t2m"]
    ens_dict["ifs_minus_gfs_precip"] = wide["ecmwf_ifs_precip_3h"] - wide["gfs_precip_3h"]
    ens_dict["icon_minus_gfs_precip"] = wide["icon_precip_3h"] - wide["gfs_precip_3h"]
    ens_dict["dewpoint_depression_ens"] = ens_dict["t2m_ens_mean"] - ens_dict["td2m_ens_mean"]

    wide = pd.concat([wide, pd.DataFrame(ens_dict, index=wide.index)], axis=1)

    wide = wide.sort_values(["station_id", "init_time_utc", "lead_hours"]).reset_index(drop=True)
    run_grp = wide.groupby(["station_id", "init_time_utc"], sort=False)
    doy = wide["valid_time_utc"].dt.dayofyear
    utc_hr = wide["valid_time_utc"].dt.hour
    month = wide["valid_time_utc"].dt.month
    extra_dict = {
        "t2m_ens_diff_prev3h": run_grp["t2m_ens_mean"].diff(1),
        "t2m_ens_diff_next3h": run_grp["t2m_ens_mean"].shift(-1) - wide["t2m_ens_mean"],
        "mslp_ens_diff_prev6h": run_grp["mslp_ens_mean"].diff(2),
        "mslp_ens_diff_prev24h": run_grp["mslp_ens_mean"].diff(8),
        "precip_ens_sum_6h": run_grp["precip_3h_ens_mean"].transform(lambda s: s.rolling(2, min_periods=1).sum()),
        "precip_ens_sum_12h": run_grp["precip_3h_ens_mean"].transform(lambda s: s.rolling(4, min_periods=1).sum()),
        "precip_ens_sum_24h": run_grp["precip_3h_ens_mean"].transform(lambda s: s.rolling(8, min_periods=1).sum()),
        "precip_ens_centered_9h": run_grp["precip_3h_ens_mean"].transform(
            lambda s: s.rolling(3, min_periods=1, center=True).max()
        ),
        "lead_day": ((wide["lead_hours"] - 1) // 24 + 1).clip(1, 7).astype(np.int32),
        "day_of_year": doy,
        "utc_hour": utc_hr,
        "month": month,
        "season_id": _month_to_season(month),
        "doy_sin": np.sin(2 * np.pi * doy / 365.25),
        "doy_cos": np.cos(2 * np.pi * doy / 365.25),
        "hr_sin": np.sin(2 * np.pi * utc_hr / 24.0),
        "hr_cos": np.cos(2 * np.pi * utc_hr / 24.0),
    }
    wide = pd.concat([wide, pd.DataFrame(extra_dict, index=wide.index)], axis=1)

    # Merge 30-year 3-hourly climatology
    wide = wide.merge(clim_df, on=["station_id", "day_of_year", "utc_hour"], how="left")

    t2m_anom = wide["t2m_ens_mean"] - wide["t2m_clim_mean"]
    ws_anom = wide["ws10m_ens_mean"] - wide["ws10m_clim_mean"]
    anom_dict = {
        "t2m_anom": t2m_anom,
        "t2m_z_anom": t2m_anom / (wide["t2m_clim_std"].fillna(2.5) + 0.5),
        "ws10m_anom": ws_anom,
        "ws10m_z_anom": ws_anom / (wide["ws10m_clim_std"].fillna(1.0) + 0.3),
        "precip_ratio_clim": wide["precip_3h_ens_mean"] / (wide["precip_3h_clim_mean"].fillna(0.1) + 0.1),
        "precip_log1p_ens_mean": np.log1p(wide["precip_3h_ens_mean"].clip(lower=0)),
        "precip_log1p_ens_max": np.log1p(wide["precip_3h_ens_max"].clip(lower=0)),
    }
    wide = pd.concat([wide, pd.DataFrame(anom_dict, index=wide.index)], axis=1)

    # Merge static station geography + physical elevation lapse-rate adjustment
    static_cols = ["station_id", "lat", "lon", "elevation_m", "sub_region", "sub_region_code"]
    wide = wide.merge(stations_df[static_cols], on="station_id", how="left")
    wide = wide.merge(model_elev, on="station_id", how="left")

    # Add NW India regional synoptic gradients & 3-nearest-station neighborhood precip
    wide = _add_regional_synoptic_and_neighbor_features(wide, stations_df)

    # Strictly causal recent observed anomalies (obs <= init_time_utc - 3h)
    recent_ctx = _compute_recent_obs_context(obs_df, clim_df, wide[["station_id", "init_time_utc"]])
    wide = wide.merge(recent_ctx, on=["station_id", "init_time_utc"], how="left")

    # Strictly causal diurnally-matched per-model EWMA bias (obs <= init_time_utc - 3h)
    diurnal_bias = _compute_diurnal_online_model_bias(
        fc,
        obs_df,
        wide[["station_id", "init_time_utc", "utc_hour"]],
        history_forecasts_long=history_forecasts_long,
    )
    wide = wide.merge(diurnal_bias, on=["station_id", "init_time_utc", "utc_hour"], how="left")

    elev_delta = wide["elevation_m"] - wide["mean_model_elev_m"]
    decay_36 = np.exp(-wide["lead_hours"] / 36.0)
    decay_72 = np.exp(-wide["lead_hours"] / 72.0)
    wide = pd.concat(
        [
            wide,
            pd.DataFrame(
                {
                    "elev_delta_m": elev_delta,
                    "t2m_lapse_adj": -0.0065 * elev_delta.fillna(0.0),
                    "decayed_recent_t2m_anom": wide["recent_24h_t2m_anom"] * decay_36,
                    "decayed_ens_diurnal_t2m_bias": wide["ens_diurnal_t2m_bias"] * decay_72,
                    "decayed_ifs_diurnal_t2m_bias": wide["ecmwf_ifs_diurnal_t2m_bias"] * decay_72,
                    "decayed_ens_diurnal_ws10m_bias": wide["ens_diurnal_ws10m_bias"] * decay_72,
                },
                index=wide.index,
            ),
        ],
        axis=1,
    )

    if include_targets and obs_df is not None and not obs_df.empty:
        tgt = obs_df[["station_id", "valid_time_utc", "t2m_obs", "precip_3h_obs", "ws10m_obs"]].copy()
        tgt["valid_time_utc"] = pd.to_datetime(tgt["valid_time_utc"], utc=True)
        wide = wide.merge(tgt, on=["station_id", "valid_time_utc"], how="left")

    return wide


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return deterministic ordered list of active numeric ML feature columns."""
    exclude = {
        "station_id",
        "init_time_utc",
        "valid_time_utc",
        "sub_region",
        "t2m_obs",
        "precip_3h_obs",
        "ws10m_obs",
        "month",
        "day_of_year",
    }
    cols = []
    for c in df.columns:
        if c in exclude or c.startswith("ecmwf_aifs_"):
            continue
        if pd.api.types.is_numeric_dtype(df[c]) and df[c].notna().any():
            cols.append(c)
    return sorted(cols)
