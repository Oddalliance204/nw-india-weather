"""Generate live 7-day 3-hourly NW India forecasts with detailed meteorological products.

Outputs (all 25 NW India stations, 56 3-hourly IST steps):
  - Phase 1C ECMWF-anchored Stacked ML + CQR forecasts: t2m, precip_3h, pop_3h, ws10m
  - Wet-bulb rain/snow partitioning -> 3-hourly & 7-day Snowfall (cm)
  - Dense Fog Risk Index (IGP / Foothills): combines RH, dewpoint depression, light wind,
    night/morning diurnal phase, and 850hPa-2m thermal inversion strength
  - Official IMD Cold-Wave / Severe Cold-Wave / Frost & Heatwave Advisory flags
  - Apparent / Feels-Like Temperature (Wind Chill / Heat Index)
  - Plain-English 3-hourly Weather Condition & Daily Advisories
  - Automatic archival into the 30-Day Live Verification Ledger
"""

from __future__ import annotations

import logging

import joblib
import numpy as np
import pandas as pd

from nw_weather.config import ARTIFACTS_DIR, DATA_DIR, ensure_dirs, load_stations_df
from nw_weather.evaluation.live_tracker import archive_forecast_snapshot, score_live_ledger
from nw_weather.features.build_features import build_feature_matrix
from nw_weather.models.station_calibrator import apply_station_calibrator
from nw_weather.models.train_all import predict_with_bundle

logger = logging.getLogger(__name__)


def _confidence_label(t2m_spread: float, pop_spread: float) -> str:
    if np.isnan(t2m_spread):
        return "medium"
    if t2m_spread <= 1.2 and pop_spread <= 0.25:
        return "high"
    if t2m_spread <= 2.4 and pop_spread <= 0.45:
        return "medium"
    return "low"


def _wet_bulb_stull(t_c: np.ndarray, rh_pct: np.ndarray) -> np.ndarray:
    """Stull (2011) empirical wet-bulb temperature (°C) — gold standard for rain/snow phase."""
    rh = np.clip(np.where(np.isnan(rh_pct), 70.0, rh_pct), 5.0, 100.0)
    return (
        t_c * np.arctan(0.151977 * np.sqrt(rh + 8.313659))
        + np.arctan(t_c + rh)
        - np.arctan(rh - 1.676331)
        + 0.00391838 * (rh**1.5) * np.arctan(0.023101 * rh)
        - 4.686035
    )


def _feels_like(t_c: np.ndarray, rh_pct: np.ndarray, ws_ms: np.ndarray) -> np.ndarray:
    """Apparent temperature: Wind Chill (t<=10°C, v>1.3 m/s), Heat Index (t>=27°C), else t2m."""
    v_kmh = np.clip(ws_ms * 3.6, 0.0, None)
    rh = np.clip(np.where(np.isnan(rh_pct), 50.0, rh_pct), 1.0, 100.0)
    wc = 13.12 + 0.6215 * t_c - 11.37 * (np.maximum(v_kmh, 4.8) ** 0.16) + 0.3965 * t_c * (np.maximum(v_kmh, 4.8) ** 0.16)
    # Steadman / Rothfusz simplified heat index in °C
    hi = t_c + 0.33 * (rh / 100.0 * 6.105 * np.exp(17.27 * t_c / (237.7 + t_c))) - 0.70 * ws_ms - 4.0
    out = np.where((t_c <= 10.0) & (v_kmh >= 4.8), wc, t_c)
    out = np.where((t_c >= 27.0) & (rh >= 40.0), np.maximum(t_c, hi), out)
    return out


def _deg_to_cardinal(deg: float) -> str:
    if np.isnan(deg):
        return "—"
    dirs = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
    return dirs[int((deg + 11.25) // 22.5) % 16]


def run_live_inference() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run 7-day 3-hourly inference over live multi-model forecasts & compute detailed products."""
    ensure_dirs()
    stations_df = load_stations_df()
    clim_df = pd.read_parquet(DATA_DIR / "climatology" / "climatology_3h.parquet")
    obs_df = pd.read_parquet(DATA_DIR / "observations" / "obs_3h.parquet")
    live_surf = pd.read_parquet(DATA_DIR / "live_forecasts" / "live_surface_latest.parquet")
    upper_path = DATA_DIR / "live_forecasts" / "live_upper_latest.parquet"
    live_upper = pd.read_parquet(upper_path) if upper_path.exists() else pd.DataFrame()
    artifacts = joblib.load(ARTIFACTS_DIR / "nw_weather_models.joblib")

    recent_arch_parts = []
    for p in sorted((DATA_DIR / "raw_forecasts").glob("archive_*.parquet")):
        a = pd.read_parquet(p, columns=["station_id", "model", "init_time_utc", "valid_time_utc", "lead_hours", "t2m", "ws10m"])
        a["valid_time_utc"] = pd.to_datetime(a["valid_time_utc"], utc=True)
        cutoff = pd.to_datetime(live_surf["init_time_utc"].max(), utc=True) - pd.Timedelta(days=16)
        a = a[(a["lead_hours"] <= 24) & (a["valid_time_utc"] >= cutoff)]
        if not a.empty:
            recent_arch_parts.append(a)
    hist_for_bias = pd.concat(recent_arch_parts, ignore_index=True) if recent_arch_parts else None

    feat_live = build_feature_matrix(
        live_surf,
        clim_df,
        obs_df=obs_df,
        stations_df=stations_df,
        include_targets=False,
        history_forecasts_long=hist_for_bias,
    )
    preds = predict_with_bundle(artifacts, feat_live)
    out = pd.concat([feat_live.reset_index(drop=True), preds.reset_index(drop=True)], axis=1)

    # Stage 2 (Phase 2A): Apply Real IMD/WMO Station-Truth Microclimate & Bias Calibrator
    cal_path = ARTIFACTS_DIR / "station_calibrator.joblib"
    if cal_path.exists():
        cal_bundle = joblib.load(cal_path)
        out = apply_station_calibrator(cal_bundle, out)
        logger.info(
            "Applied Phase 2A Station-Truth Calibrator (mean |ΔT|=%.2f°C across 25 stations)",
            float(out["station_cal_delta_t2m"].abs().mean()),
        )

    # Upper-air WD & fog-inversion diagnostics
    if not live_upper.empty:
        u_cols = ["station_id", "valid_time_utc"] + [c for c in ["t850", "z500", "rh700", "cape"] if c in live_upper.columns]
        u_sub = live_upper[u_cols].drop_duplicates(subset=["station_id", "valid_time_utc"]).copy()
        u_sub["valid_time_utc"] = pd.to_datetime(u_sub["valid_time_utc"], utc=True)
        out = out.merge(u_sub, on=["station_id", "valid_time_utc"], how="left")
        out["inversion_index_c"] = (out["t850"] - out["pred_t2m_mean"]) if "t850" in out.columns else np.nan
    else:
        for c in ("t850", "z500", "rh700", "cape", "inversion_index_c"):
            out[c] = np.nan

    # IST presentation timestamps
    out["valid_time_ist"] = out["valid_time_utc"] + pd.Timedelta(hours=5, minutes=30)
    out["ist_date"] = out["valid_time_ist"].dt.strftime("%Y-%m-%d")
    out["ist_hour"] = out["valid_time_ist"].dt.hour
    out["ist_label"] = out["valid_time_ist"].dt.strftime("%d %b %H:%M IST")

    # Detailed Product 1: Wind Direction & Apparent / Feels-Like Temperature
    t_arr = out["pred_t2m_mean"].to_numpy(dtype=np.float64)
    rh_arr = out["rh2m_ens_mean"].to_numpy(dtype=np.float64) if "rh2m_ens_mean" in out.columns else np.full(len(out), 65.0)
    td_arr = out["td2m_ens_mean"].to_numpy(dtype=np.float64) if "td2m_ens_mean" in out.columns else (t_arr - (100.0 - rh_arr) / 5.0)
    ws_arr = out["pred_ws10m_mean"].to_numpy(dtype=np.float64)
    p_arr = out["pred_precip_3h"].to_numpy(dtype=np.float64)
    pop_arr = out["pred_pop_3h"].to_numpy(dtype=np.float64)
    cld_arr = out["cloud_ens_mean"].to_numpy(dtype=np.float64) if "cloud_ens_mean" in out.columns else np.full(len(out), np.nan)
    inv_arr = out["inversion_index_c"].to_numpy(dtype=np.float64)

    out["feels_like_c"] = _feels_like(t_arr, rh_arr, ws_arr)
    out["wet_bulb_c"] = _wet_bulb_stull(t_arr, rh_arr)
    out["dewpoint_dep_c"] = np.clip(t_arr - td_arr, 0.0, None)

    u = out["u10_ens_mean"].to_numpy(dtype=np.float64) if "u10_ens_mean" in out.columns else np.full(len(out), np.nan)
    v = out["v10_ens_mean"].to_numpy(dtype=np.float64) if "v10_ens_mean" in out.columns else np.full(len(out), np.nan)
    from_deg = ((np.degrees(np.arctan2(u, v)) + 360.0) % 360.0 + 180.0) % 360.0
    out["wind_dir_deg"] = from_deg
    out["wind_cardinal"] = [_deg_to_cardinal(d) for d in from_deg]

    # Detailed Product 2: Snowfall Partitioning (cm) via Wet-Bulb Temperature (Stull)
    # Smooth snow fraction: 100% snow when Tw <= 0.0°C, mixed 0.0..1.5°C, 0% above 1.5°C
    # Snow-to-liquid ratio: ~10:1 near 0°C -> ~14:1 below -5°C (1 mm SWE ~= 1.0..1.4 cm snow)
    tw = out["wet_bulb_c"].to_numpy(dtype=np.float64)
    snow_frac = np.clip((1.5 - tw) / 1.5, 0.0, 1.0)
    # Only allow significant snowfall at cold temps / hill elevation
    slr = np.clip(1.0 + np.maximum(0.0, -t_arr) * 0.08, 1.0, 1.6)
    out["snow_frac"] = snow_frac
    out["pred_snow_3h_cm"] = np.round(p_arr * snow_frac * slr, 2)
    out["pred_rain_only_3h_mm"] = np.round(p_arr * (1.0 - snow_frac), 2)

    # Detailed Product 3: Indo-Gangetic Plains / Valley Dense Fog Risk Index
    ist_hr = out["ist_hour"].to_numpy()
    is_fog_window = (ist_hr >= 22) | (ist_hr <= 10)
    ws_kmh = ws_arr * 3.6
    fog_score = (
        (rh_arr >= 88.0).astype(int) * 2
        + (rh_arr >= 94.0).astype(int) * 1
        + (out["dewpoint_dep_c"].to_numpy() <= 1.8).astype(int) * 2
        + (ws_kmh <= 9.0).astype(int) * 1
        + is_fog_window.astype(int) * 1
        + (np.nan_to_num(inv_arr, nan=-5.0) >= 0.0).astype(int) * 1
        - (p_arr >= 1.0).astype(int) * 2  # Active rain washes out radiation fog
    )
    out["fog_risk"] = np.select(
        [fog_score >= 6, fog_score >= 4],
        ["high", "moderate"],
        default="low",
    )

    # Detailed Product 4: Official IMD Cold-Wave / Frost & Heatwave Advisory Flags
    dep_clim = t_arr - out["t2m_clim_mean"].to_numpy(dtype=np.float64)
    out["temp_departure_c"] = dep_clim
    is_hill = out["elevation_m"].to_numpy() >= 1000.0
    severe_cw = ((~is_hill) & ((t_arr <= 2.0) | ((t_arr <= 10.0) & (dep_clim <= -6.5)))) | (is_hill & (t_arr <= 0.0) & (dep_clim <= -6.5))
    cold_wave = ((~is_hill) & ((t_arr <= 4.0) | ((t_arr <= 10.0) & (dep_clim <= -4.5)))) | (is_hill & (t_arr <= 0.0) & (dep_clim <= -4.5))
    heat_wave = (~is_hill) & (t_arr >= 40.0) & (dep_clim >= 4.5)
    out["cold_wave_alert"] = np.select(
        [severe_cw, cold_wave, heat_wave],
        ["severe_cold_wave", "cold_wave", "heatwave"],
        default="none",
    )

    # Detailed Product 5: Plain-English 3-Hourly Weather Condition Label
    conds = []
    for p, sn, pop, cld, fg, cw in zip(p_arr, out["pred_snow_3h_cm"], pop_arr, cld_arr, out["fog_risk"], out["cold_wave_alert"]):
        if sn >= 2.0:
            conds.append("Heavy Snow")
        elif sn >= 0.3:
            conds.append("Snow Showers")
        elif p >= 4.0:
            conds.append("Heavy Rain")
        elif p >= 0.8 or pop >= 0.60:
            conds.append("Rain")
        elif p >= 0.15 or pop >= 0.35:
            conds.append("Light Rain / Drizzle")
        elif fg == "high":
            conds.append("Dense Fog Risk")
        elif fg == "moderate" and (np.isnan(cld) or cld < 60):
            conds.append("Mist / Shallow Fog")
        elif not np.isnan(cld) and cld >= 75:
            conds.append("Overcast")
        elif not np.isnan(cld) and cld >= 35:
            conds.append("Partly Cloudy")
        elif cw in ("cold_wave", "severe_cold_wave"):
            conds.append("Clear & Cold")
        else:
            conds.append("Clear")
    out["weather_condition"] = conds

    out["confidence"] = [
        _confidence_label(ts, abs(fr - 0.5) if not np.isnan(fr) else 0.0)
        for ts, fr in zip(out["t2m_ens_std"], out["frac_models_rain_0p1"])
    ]
    out["wd_precip_alert"] = np.select(
        [
            (out["pred_precip_3h"] >= 4.0) | (out["pred_snow_3h_cm"] >= 3.0) | (out["pred_pop_heavy_3h"] >= 0.45),
            (out["pred_precip_3h"] >= 0.8) | (out["pred_snow_3h_cm"] >= 0.5) | (out["pred_pop_3h"] >= 0.55),
            out["pred_pop_3h"] >= 0.30,
        ],
        ["heavy", "moderate", "light"],
        default="none",
    )

    out = out.merge(stations_df[["station_id", "name", "state", "imd_id", "is_major_city"]], on="station_id", how="left")
    out.to_parquet(DATA_DIR / "predictions" / "forecast_7d_latest.parquet", index=False)

    # Freeze into the 30-day permanent verification ledger & update ledger report!
    archive_forecast_snapshot(out)
    score_live_ledger()

    # Daily IST rollup table (now includes Snowfall cm, Fog Risk, Cold Wave, Feels-Like, Dominant Condition)
    def _max_risk(s: pd.Series) -> str:
        vals = set(s.dropna())
        if "high" in vals:
            return "high"
        if "moderate" in vals:
            return "moderate"
        return "low"

    def _max_cw(s: pd.Series) -> str:
        vals = set(s.dropna())
        for k in ("severe_cold_wave", "cold_wave", "heatwave"):
            if k in vals:
                return k
        return "none"

    daily = (
        out.groupby(["station_id", "name", "state", "sub_region", "ist_date"], as_index=False)
        .agg(
            t2m_min_c=("pred_t2m_mean", "min"),
            t2m_max_c=("pred_t2m_mean", "max"),
            feels_min_c=("feels_like_c", "min"),
            feels_max_c=("feels_like_c", "max"),
            t2m_clim_min_c=("t2m_clim_mean", "min"),
            t2m_clim_max_c=("t2m_clim_mean", "max"),
            precip_24h_mm=("pred_precip_3h", "sum"),
            precip_24h_p90_mm=("pred_precip_3h_p90", "sum"),
            snow_24h_cm=("pred_snow_3h_cm", "sum"),
            pop_max_pct=("pred_pop_3h", lambda s: float(np.nanmax(s) * 100.0)),
            ws10m_max_ms=("pred_ws10m_mean", "max"),
            rh_mean_pct=("rh2m_ens_mean", "mean"),
            cloud_mean_pct=("cloud_ens_mean", "mean"),
            fog_risk_max=("fog_risk", _max_risk),
            cold_wave_flag=("cold_wave_alert", _max_cw),
            t2m_spread_avg=("t2m_ens_std", "mean"),
            z500_min_m=("z500", "min"),
            inversion_max_c=("inversion_index_c", "max"),
            n_slots=("lead_hours", "count"),
        )
        .sort_values(["station_id", "ist_date"])
        .reset_index(drop=True)
    )
    daily.to_parquet(DATA_DIR / "predictions" / "daily_summary_latest.parquet", index=False)
    logger.info("Saved detailed 7-day 3-hourly predictions (%d rows) and daily summary (%d rows)", len(out), len(daily))
    return out, daily


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    f3h, fday = run_live_inference()
    print("=== TOP SNOWFALL & RAINFALL STATIONS (7-DAY WD FORECAST) ===")
    summary = (
        fday.groupby(["name", "state"])
        .agg(
            rain_7d_mm=("precip_24h_mm", "sum"),
            snow_7d_cm=("snow_24h_cm", "sum"),
            min_t=("t2m_min_c", "min"),
            fog_days=("fog_risk_max", lambda s: int((s == "high").sum())),
            cw_days=("cold_wave_flag", lambda s: int((s != "none").sum())),
        )
        .sort_values("rain_7d_mm", ascending=False)
    )
    print(summary.head(15).to_string())
