"""FastAPI application serving NW India 7-day 3-hourly ML forecasts, live IMD verification & exports."""

from __future__ import annotations

import io
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse

from nw_weather.config import DATA_DIR, load_stations_df
from nw_weather.inference.predict_7d import run_live_inference
from nw_weather.ingest.forecasts_live import fetch_live_forecasts
from nw_weather.ingest.imd_client import fetch_imd_snapshot, load_cached_imd

WEB_DIR = Path(__file__).resolve().parents[1] / "web"

app = FastAPI(
    title="NW India 7-Day Multi-Model Weather AI & Live IMD Dashboard",
    version="0.2.0",
)

app.add_middleware(GZipMiddleware, minimum_size=1000)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Lightweight in-memory mtime caches (avoid re-reading 1.25 MB parquets on every refresh)
_PARQUET_CACHE: dict[str, tuple[float, pd.DataFrame]] = {}
_MAP_FRAMES_CACHE: dict[str, Any] = {"key": None, "payload": None}


def _read_parquet_cached(path: Path) -> pd.DataFrame:
    mtime = path.stat().st_mtime
    key = str(path)
    hit = _PARQUET_CACHE.get(key)
    if hit is not None and hit[0] == mtime:
        return hit[1]
    df = pd.read_parquet(path)
    _PARQUET_CACHE[key] = (mtime, df)
    return df


def _clean_val(v: Any) -> Any:
    if v is None:
        return None
    if isinstance(v, (np.floating, float)):
        if math.isnan(v) or math.isinf(v):
            return None
        return round(float(v), 3)
    if isinstance(v, (np.integer, int)):
        return int(v)
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if isinstance(v, pd.Timestamp):
        return v.isoformat()
    if pd.isna(v):
        return None
    return v


def _df_to_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    return [{k: _clean_val(v) for k, v in row.items()} for row in df.to_dict(orient="records")]


def _load_forecast_3h() -> pd.DataFrame:
    p = DATA_DIR / "predictions" / "forecast_7d_latest.parquet"
    if not p.exists():
        # Fast cold-start fallback: serve newest archived ledger run while background cycle refreshes
        ledger_dir = DATA_DIR / "predictions" / "ledger"
        snaps = sorted(ledger_dir.glob("pred_*.parquet")) if ledger_dir.exists() else []
        if snaps:
            return _read_parquet_cached(snaps[-1])
        raise HTTPException(status_code=503, detail="Live 7-day forecast has not been generated yet.")
    return _read_parquet_cached(p)


def _load_daily() -> pd.DataFrame:
    p = DATA_DIR / "predictions" / "daily_summary_latest.parquet"
    if not p.exists():
        f3h = _load_forecast_3h()
        # Derive lightweight daily summary from archived ledger snapshot during cold start
        f3h = f3h.copy()
        if "ist_date" not in f3h.columns:
            vt = pd.to_datetime(f3h["valid_time_utc"], utc=True) + pd.Timedelta(hours=5, minutes=30)
            f3h["ist_date"] = vt.dt.strftime("%Y-%m-%d")
        agg_kwargs: dict[str, Any] = {
            "t2m_min_c": ("pred_t2m_mean", "min"),
            "t2m_max_c": ("pred_t2m_mean", "max"),
            "precip_24h_mm": ("pred_precip_3h", "sum"),
            "pop_max_pct": ("pred_pop_3h", lambda s: float(np.nanmax(s) * 100.0) if len(s) else 0.0),
            "ws10m_max_ms": ("pred_ws10m_mean", "max"),
            "t2m_clim_min_c": ("t2m_clim_mean", "min") if "t2m_clim_mean" in f3h.columns else ("pred_t2m_mean", lambda s: np.nan),
            "t2m_clim_max_c": ("t2m_clim_mean", "max") if "t2m_clim_mean" in f3h.columns else ("pred_t2m_mean", lambda s: np.nan),
            "z500_min_m": ("z500", "min") if "z500" in f3h.columns else ("pred_t2m_mean", lambda s: np.nan),
            "snow_24h_cm": ("pred_snow_cm", "sum") if "pred_snow_cm" in f3h.columns else ("pred_precip_3h", lambda s: 0.0),
        }
        return f3h.groupby(["station_id", "ist_date"], as_index=False).agg(**agg_kwargs)
    return _read_parquet_cached(p)


@app.get("/", response_class=HTMLResponse)
def index() -> Any:
    html_path = WEB_DIR / "index.html"
    if not html_path.exists():
        return HTMLResponse("<h1>NW India Weather Dashboard initializing...</h1>")
    return FileResponse(html_path)


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/overview")
def get_overview() -> dict[str, Any]:
    stations_df = load_stations_df()
    f3h = _load_forecast_3h()
    daily = _load_daily()
    imd_df = load_cached_imd(max_age_minutes=5)

    init_utc = pd.to_datetime(f3h["init_time_utc"].iloc[0], utc=True)
    init_ist = init_utc + pd.Timedelta(hours=5, minutes=30)

    first_date = sorted(daily["ist_date"].unique())[0]
    today_daily = daily[daily["ist_date"] == first_date].copy()
    agg_7d = daily.groupby("station_id", as_index=False).agg(
        total_7d_rain_mm=("precip_24h_mm", "sum"),
        total_7d_snow_cm=("snow_24h_cm", "sum") if "snow_24h_cm" in daily.columns else ("precip_24h_mm", lambda s: 0.0),
        peak_24h_rain_mm=("precip_24h_mm", "max"),
        max_7d_pop_pct=("pop_max_pct", "max"),
        min_7d_temp_c=("t2m_min_c", "min"),
        max_7d_temp_c=("t2m_max_c", "max"),
        max_7d_wind_ms=("ws10m_max_ms", "max"),
        min_z500_m=("z500_min_m", "min"),
        fog_high_days=("fog_risk_max", lambda s: int((s == "high").sum())) if "fog_risk_max" in daily.columns else ("precip_24h_mm", lambda s: 0),
        cold_wave_days=("cold_wave_flag", lambda s: int((s != "none").sum())) if "cold_wave_flag" in daily.columns else ("precip_24h_mm", lambda s: 0),
    )

    merged = stations_df.merge(
        today_daily[["station_id", "t2m_min_c", "t2m_max_c", "t2m_clim_max_c", "precip_24h_mm", "pop_max_pct", "ws10m_max_ms"]],
        on="station_id",
        how="left",
    ).merge(agg_7d, on="station_id", how="left")

    if not imd_df.empty:
        imd_cols = [
            "station_id",
            "imd_current_temp_c",
            "imd_current_rh_pct",
            "imd_current_wind_kmh",
            "imd_today_max_c",
            "imd_today_min_c",
            "imd_max_departure_c",
            "imd_past_24h_rain_mm",
            "imd_day1_max_c",
            "imd_day1_min_c",
            "imd_day1_desc",
            "imd_source",
            "imd_obs_time",
            "fetched_at_utc",
        ]
        keep = [c for c in imd_cols if c in imd_df.columns]
        merged = merged.merge(imd_df[keep].drop_duplicates("station_id"), on="station_id", how="left")

    def _wd_level(row: pd.Series) -> str:
        r7 = row.get("total_7d_rain_mm", 0) or 0
        pop = row.get("max_7d_pop_pct", 0) or 0
        if r7 >= 20.0 or (r7 >= 10.0 and pop >= 65):
            return "high"
        if r7 >= 5.0 or pop >= 45:
            return "moderate"
        if r7 >= 1.0 or pop >= 25:
            return "light"
        return "low"

    merged["wd_impact"] = merged.apply(_wd_level, axis=1)
    live_models = [
        m for m in ["ecmwf_ifs", "ecmwf_aifs", "gfs", "icon", "gem"]
        if f"{m}_t2m" in f3h.columns and f3h[f"{m}_t2m"].notna().any()
    ]
    top_rain = merged.sort_values("total_7d_rain_mm", ascending=False).head(5)[
        ["station_id", "name", "state", "total_7d_rain_mm", "max_7d_pop_pct"]
    ]

    return {
        "init_time_utc": init_utc.isoformat(),
        "init_time_ist": init_ist.strftime("%d %b %Y %H:%M IST"),
        "live_models": live_models,
        "station_count": int(len(merged)),
        "stations": _df_to_records(merged),
        "wd_top_precip_stations": _df_to_records(top_rain),
    }


@app.get("/api/forecast/{station_id}")
def get_station_forecast(station_id: str) -> dict[str, Any]:
    stations_df = load_stations_df()
    st_row = stations_df[stations_df["station_id"] == station_id]
    if st_row.empty:
        raise HTTPException(status_code=404, detail=f"Unknown station_id: {station_id}")

    f3h = _load_forecast_3h()
    sub = f3h[f3h["station_id"] == station_id].sort_values("valid_time_utc").copy()
    if sub.empty:
        raise HTTPException(status_code=404, detail=f"No forecast rows for station_id: {station_id}")

    daily = _load_daily()
    daily_sub = daily[daily["station_id"] == station_id].sort_values("ist_date").copy()

    imd_df = load_cached_imd(max_age_minutes=5)
    imd_rec: dict[str, Any] = {}
    if not imd_df.empty:
        m = imd_df[imd_df["station_id"] == station_id]
        if not m.empty:
            imd_rec = _df_to_records(m.head(1))[0]

    keep_cols = [
        "valid_time_utc",
        "valid_time_ist",
        "ist_date",
        "ist_label",
        "lead_hours",
        "lead_day",
        "pred_t2m_mean",
        "pred_t2m_p10",
        "pred_t2m_p50",
        "pred_t2m_p90",
        "t2m_ens_mean",
        "t2m_ens_std",
        "t2m_clim_mean",
        "t2m_clim_p10",
        "t2m_clim_p90",
        "ecmwf_ifs_t2m",
        "ecmwf_aifs_t2m",
        "gfs_t2m",
        "icon_t2m",
        "gem_t2m",
        "pred_precip_3h",
        "pred_precip_3h_p90",
        "pred_pop_3h",
        "pred_pop_heavy_3h",
        "precip_3h_ens_mean",
        "ecmwf_ifs_precip_3h",
        "ecmwf_aifs_precip_3h",
        "gfs_precip_3h",
        "icon_precip_3h",
        "gem_precip_3h",
        "pop_3h_clim_0p1",
        "pred_ws10m_mean",
        "pred_ws10m_p10",
        "pred_ws10m_p90",
        "ws10m_ens_mean",
        "ws10m_clim_mean",
        "mslp_ens_mean",
        "rh2m_ens_mean",
        "cloud_ens_mean",
        "t850",
        "z500",
        "rh700",
        "cape",
        "inversion_index_c",
        "feels_like_c",
        "wet_bulb_c",
        "pred_snow_3h_cm",
        "pred_rain_only_3h_mm",
        "wind_cardinal",
        "temp_departure_c",
        "station_cal_delta_t2m",
        "fog_risk",
        "cold_wave_alert",
        "weather_condition",
        "confidence",
        "wd_precip_alert",
    ]
    avail_cols = [c for c in keep_cols if c in sub.columns]

    # Per-model 7-day total & peak 3h rainfall comparison for this station
    model_rain_specs = [
        ("ml_blend", "Stacked ML Blend", "pred_precip_3h", True),
        ("ecmwf_ifs", "ECMWF IFS 9km ★", "ecmwf_ifs_precip_3h", True),
        ("ecmwf_aifs", "ECMWF AIFS (AI)", "ecmwf_aifs_precip_3h", False),
        ("icon", "DWD ICON 13km", "icon_precip_3h", False),
        ("gfs", "NOAA GFS 0.25°", "gfs_precip_3h", False),
        ("gem", "CMC GEM 15km", "gem_precip_3h", False),
    ]
    model_rain_summary = []
    for key, label, col, featured in model_rain_specs:
        if col in sub.columns and sub[col].notna().any():
            vals = sub[col].fillna(0.0).clip(lower=0.0)
            model_rain_summary.append(
                {
                    "model_key": key,
                    "label": label,
                    "featured": featured,
                    "total_7d_mm": round(float(vals.sum()), 1),
                    "peak_3h_mm": round(float(vals.max()), 1),
                    "wet_slots": int((vals >= 0.1).sum()),
                }
            )

    return {
        "station": _df_to_records(st_row)[0],
        "imd": imd_rec,
        "daily": _df_to_records(daily_sub),
        "model_rain_summary": model_rain_summary,
        "series_3h": _df_to_records(sub[avail_cols]),
    }


@app.get("/api/export/{station_id}.csv")
def export_station_csv(station_id: str) -> StreamingResponse:
    f3h = _load_forecast_3h()
    sub = f3h[f3h["station_id"] == station_id].sort_values("valid_time_utc").copy()
    if sub.empty:
        raise HTTPException(status_code=404, detail=f"No forecast rows for station_id: {station_id}")

    export_cols = [
        "station_id",
        "name",
        "valid_time_utc",
        "ist_label",
        "lead_hours",
        "pred_t2m_mean",
        "pred_t2m_p10",
        "pred_t2m_p50",
        "pred_t2m_p90",
        "t2m_clim_mean",
        "pred_precip_3h",
        "pred_precip_3h_p90",
        "pred_snow_3h_cm",
        "pred_pop_3h",
        "pred_ws10m_mean",
        "pred_ws10m_p10",
        "pred_ws10m_p90",
        "wind_cardinal",
        "feels_like_c",
        "rh2m_ens_mean",
        "cloud_ens_mean",
        "fog_risk",
        "cold_wave_alert",
        "weather_condition",
        "station_cal_delta_t2m",
        "ecmwf_ifs_t2m",
        "ecmwf_aifs_t2m",
        "gfs_t2m",
        "icon_t2m",
        "gem_t2m",
        "confidence",
        "wd_precip_alert",
    ]
    cols = [c for c in export_cols if c in sub.columns]
    buf = io.StringIO()
    sub[cols].to_csv(buf, index=False)
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{station_id}_7d_3h_forecast.csv"'},
    )


@app.get("/api/compare")
def compare_stations(a: str = Query("IN_DEL_SAF"), b: str = Query("IN_SXR")) -> dict[str, Any]:
    return {
        "station_a": get_station_forecast(a),
        "station_b": get_station_forecast(b),
    }


@app.get("/api/imd/daily-extremes")
def get_imd_daily_extremes() -> Any:
    """Serve daily recorded IMD/WMO Min & Max across all NW India districts + tweet texts."""
    p = DATA_DIR / "imd" / "daily_extremes_latest.json"
    if not p.exists():
        return {"obs_date": None, "obs_date_label": "—", "station_count": 0, "records": [], "top_min": [], "top_max": [], "tweets": {}, "highlights": {}}
    data = json.loads(p.read_text(encoding="utf-8"))
    hist_p = DATA_DIR / "imd" / "daily_extremes_history.parquet"
    if hist_p.exists():
        hdf = _read_parquet_cached(hist_p)
        data["archive_days"] = int(hdf["obs_date"].nunique()) if "obs_date" in hdf.columns else 1
        data["archive_rows"] = int(len(hdf))
        data["archive_kb"] = round(hist_p.stat().st_size / 1024.0, 1)
    state_dir = DATA_DIR / "imd" / "archive_by_state"
    if state_dir.exists():
        data["state_archives"] = sorted(
            [
                {"slug": f.stem, "label": f.stem.replace("_", " "), "kb": round(f.stat().st_size / 1024.0, 1)}
                for f in state_dir.glob("*.csv")
            ],
            key=lambda x: x["label"],
        )
    return JSONResponse(data, headers={"Cache-Control": "public, max-age=600"})


@app.get("/api/imd/daily-extremes/archive/{state_slug}.csv")
def export_imd_extremes_state_csv(state_slug: str) -> Any:
    """Download a single state's human-readable daily IMD extremes archive CSV (newest date first)."""
    safe_slug = "".join(ch for ch in state_slug if ch.isalnum() or ch == "_")
    csv_path = DATA_DIR / "imd" / "archive_by_state" / f"{safe_slug}.csv"
    if not csv_path.exists():
        raise HTTPException(status_code=404, detail=f"State archive not found for {safe_slug}.")
    return FileResponse(
        csv_path,
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="nw_india_imd_{safe_slug}.csv"'},
    )


@app.get("/api/imd/daily-extremes/archive.csv")
def export_imd_extremes_archive_csv() -> Any:
    """Download the permanent multi-year daily IMD/WMO district extremes archive as CSV."""
    hist_p = DATA_DIR / "imd" / "daily_extremes_history.parquet"
    if not hist_p.exists():
        raise HTTPException(status_code=404, detail="Daily extremes archive not initialized yet.")
    df = _read_parquet_cached(hist_p)
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="nw_india_imd_daily_extremes_archive.csv"'},
    )


@app.get("/api/imd/major-cities")
def get_imd_major_cities() -> dict[str, Any]:
    imd_df = load_cached_imd(max_age_minutes=5)
    f3h = _load_forecast_3h()
    daily = _load_daily()
    first_date = sorted(daily["ist_date"].unique())[0]
    today_ml = daily[daily["ist_date"] == first_date][
        ["station_id", "t2m_min_c", "t2m_max_c", "precip_24h_mm", "pop_max_pct"]
    ]

    if imd_df.empty:
        return {"updated_at_utc": None, "live_error_summary": {}, "cities": []}

    # Match nearest 3-hour forecast slot to current UTC time for live nowcast verification
    now_utc = pd.Timestamp(datetime.now(timezone.utc))
    f3h_t = f3h.copy()
    f3h_t["valid_time_utc"] = pd.to_datetime(f3h_t["valid_time_utc"], utc=True)
    f3h_t["dt_diff"] = (f3h_t["valid_time_utc"] - now_utc).abs()
    nearest = f3h_t.sort_values("dt_diff").groupby("station_id", as_index=False).first()

    near_cols = ["station_id", "ist_label", "pred_t2m_mean", "t2m_ens_mean", "ecmwf_ifs_t2m", "ecmwf_aifs_t2m", "gfs_t2m", "icon_t2m", "gem_t2m"]
    near_keep = [c for c in near_cols if c in nearest.columns]

    major = (
        imd_df[imd_df["is_major_city"] == True]  # noqa: E712
        .merge(today_ml, on="station_id", how="left")
        .merge(nearest[near_keep], on="station_id", how="left")
    )
    major["live_ml_err_c"] = major["pred_t2m_mean"] - major["imd_current_temp_c"]
    major["live_ifs_err_c"] = (major["ecmwf_ifs_t2m"] - major["imd_current_temp_c"]) if "ecmwf_ifs_t2m" in major.columns else np.nan
    major["live_gfs_err_c"] = (major["gfs_t2m"] - major["imd_current_temp_c"]) if "gfs_t2m" in major.columns else np.nan

    # Compute live aggregate MAE across stations reporting live IMD/METAR right now
    live_summary: dict[str, Any] = {}
    valid_live = major["imd_current_temp_c"].notna()
    if valid_live.sum() >= 2:
        live_summary["n_live_cities"] = int(valid_live.sum())
        for label, col in [
            ("ml_blend", "pred_t2m_mean"),
            ("raw_ens_mean", "t2m_ens_mean"),
            ("ecmwf_ifs", "ecmwf_ifs_t2m"),
            ("ecmwf_aifs", "ecmwf_aifs_t2m"),
            ("gfs", "gfs_t2m"),
            ("icon", "icon_t2m"),
            ("gem", "gem_t2m"),
        ]:
            if col in major.columns:
                m_ok = valid_live & major[col].notna()
                if m_ok.sum() >= 2:
                    err = major.loc[m_ok, col] - major.loc[m_ok, "imd_current_temp_c"]
                    live_summary[label] = {
                        "mae_c": round(float(np.mean(np.abs(err))), 2),
                        "bias_c": round(float(np.mean(err)), 2),
                    }

    updated = _clean_val(imd_df["fetched_at_utc"].iloc[0]) if "fetched_at_utc" in imd_df.columns else None
    return {
        "updated_at_utc": updated,
        "live_error_summary": live_summary,
        "cities": _df_to_records(major),
    }


@app.post("/api/refresh-imd")
def refresh_imd() -> dict[str, Any]:
    df = fetch_imd_snapshot()
    return {
        "status": "ok",
        "stations_updated": int(len(df)),
        "live_temp_count": int(df["imd_current_temp_c"].notna().sum()),
    }


@app.post("/api/refresh-all")
def refresh_all() -> dict[str, Any]:
    from nw_weather.ingest.synoptic_grid import fetch_subcontinent_wind_grid

    imd_df = fetch_imd_snapshot()
    surf, _ = fetch_live_forecasts(batch_size=5)
    grid_ok = False
    try:
        fetch_subcontinent_wind_grid()
        grid_ok = True
    except Exception:
        grid_ok = False
    f3h, _ = run_live_inference()
    return {
        "status": "ok",
        "imd_live_count": int(imd_df["imd_current_temp_c"].notna().sum()),
        "live_surface_rows": int(len(surf)),
        "synoptic_grid_updated": grid_ok,
        "forecast_rows": int(len(f3h)),
    }


def _deg_to_cardinal(deg: float | None) -> str:
    if deg is None or math.isnan(deg):
        return "—"
    dirs = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
    return dirs[int((deg + 11.25) // 22.5) % 16]


@app.get("/api/map-frames")
def get_map_frames() -> dict[str, Any]:
    """Return 56 3-hourly meteorological map frames (rain, wind speed/direction, temp, PoP) for all 25 stations."""
    p = DATA_DIR / "predictions" / "forecast_7d_latest.parquet"
    cache_key = p.stat().st_mtime if p.exists() else None
    if cache_key is not None and _MAP_FRAMES_CACHE["key"] == cache_key and _MAP_FRAMES_CACHE["payload"] is not None:
        return _MAP_FRAMES_CACHE["payload"]

    f3h = _load_forecast_3h().copy()
    f3h["valid_time_utc"] = pd.to_datetime(f3h["valid_time_utc"], utc=True)
    f3h = f3h.sort_values(["valid_time_utc", "station_id"])

    u = f3h["u10_ens_mean"].to_numpy(dtype=np.float64) if "u10_ens_mean" in f3h.columns else np.full(len(f3h), np.nan)
    v = f3h["v10_ens_mean"].to_numpy(dtype=np.float64) if "v10_ens_mean" in f3h.columns else np.full(len(f3h), np.nan)
    flow_deg = (np.degrees(np.arctan2(u, v)) + 360.0) % 360.0
    from_deg = (flow_deg + 180.0) % 360.0
    f3h["flow_deg"] = flow_deg
    f3h["from_deg"] = from_deg

    frames = []
    for valid_utc, grp in f3h.groupby("valid_time_utc", sort=True):
        ist_label = str(grp["ist_label"].iloc[0])
        lead_h = int(grp["lead_hours"].iloc[0])
        pts: dict[str, dict[str, Any]] = {}
        for r in grp.itertuples(index=False):
            fl = None if pd.isna(r.flow_deg) else round(float(r.flow_deg), 1)
            fr = None if pd.isna(r.from_deg) else round(float(r.from_deg), 1)
            ws_ms = None if pd.isna(r.pred_ws10m_mean) else float(r.pred_ws10m_mean)
            # Multi-level upper-air winds from GFS: [ws_kmh, flow_deg, from_deg]
            levels: dict[str, list[Any]] = {}
            for p_lvl in ("850", "700", "500", "300"):
                lv_ws = getattr(r, f"ws{p_lvl}", None)
                lv_wd = getattr(r, f"wd{p_lvl}", None)
                if lv_ws is not None and lv_wd is not None and not pd.isna(lv_ws) and not pd.isna(lv_wd):
                    lv_from = (float(lv_wd) + 360.0) % 360.0
                    lv_flow = (lv_from + 180.0) % 360.0
                    levels[p_lvl] = [round(float(lv_ws) * 3.6, 1), round(lv_flow, 1), round(lv_from, 1)]
            pts[str(r.station_id)] = {
                "t2m": _clean_val(r.pred_t2m_mean),
                "rain": _clean_val(r.pred_precip_3h),
                "rain_ecmwf_ifs": _clean_val(getattr(r, "ecmwf_ifs_precip_3h", None)),
                "rain_ecmwf_aifs": _clean_val(getattr(r, "ecmwf_aifs_precip_3h", None)),
                "rain_gfs": _clean_val(getattr(r, "gfs_precip_3h", None)),
                "rain_icon": _clean_val(getattr(r, "icon_precip_3h", None)),
                "rain_gem": _clean_val(getattr(r, "gem_precip_3h", None)),
                "pop": _clean_val(r.pred_pop_3h * 100.0 if not pd.isna(r.pred_pop_3h) else None),
                "ws_ms": round(ws_ms, 2) if ws_ms is not None else None,
                "ws_kmh": round(ws_ms * 3.6, 1) if ws_ms is not None else None,
                "flow_deg": fl,
                "from_deg": fr,
                "cardinal": _deg_to_cardinal(fr),
                "mslp": _clean_val(getattr(r, "mslp_ens_mean", None)),
                "w_lvl": levels,
            }
        frames.append(
            {
                "valid_time_utc": valid_utc.isoformat(),
                "ist_label": ist_label,
                "lead_hours": lead_h,
                "points": pts,
            }
        )

    payload = {"frame_count": len(frames), "frames": frames}
    if cache_key is not None:
        _MAP_FRAMES_CACHE["key"] = cache_key
        _MAP_FRAMES_CACHE["payload"] = payload
    return payload


@app.get("/api/synoptic-wind-grid")
def get_synoptic_wind_grid() -> Any:
    """Serve compact Indian-Subcontinent synoptic wind grid (8°N-42°N, 52°E-97°E) for WD/monsoon flow."""
    p = DATA_DIR / "live_forecasts" / "synoptic_wind_grid.json"
    if not p.exists():
        return {"points": [], "frames": [], "frame_count": 0}
    return FileResponse(p, media_type="application/json", headers={"Cache-Control": "public, max-age=600"})


@app.get("/api/geo/india-states")
def get_india_states_geojson() -> Any:
    """Serve official Survey-of-India state/UT boundaries (including complete J&K and Ladakh)."""
    p = DATA_DIR / "static" / "india_states.geojson"
    if not p.exists():
        raise HTTPException(status_code=404, detail="India states GeoJSON not found.")
    return FileResponse(p, media_type="application/geo+json", headers={"Cache-Control": "public, max-age=604800, immutable"})


@app.get("/api/live-ledger")
def get_live_ledger() -> dict[str, Any]:
    p = DATA_DIR / "verification" / "live_ledger_report.json"
    if not p.exists():
        return {"archived_runs_count": 0, "archived_runs": [], "obs_verification": {"n_matched": 0}, "imd_station_verification": {"n_matched": 0, "recent_matches": []}}
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


@app.get("/api/station-calibration")
def get_station_calibration() -> dict[str, Any]:
    p = DATA_DIR / "verification" / "station_calibration_report.json"
    if not p.exists():
        return {"available": False}
    with p.open("r", encoding="utf-8") as f:
        data = json.load(f)
        data["available"] = True
        return data


@app.get("/api/verification")
def get_verification() -> dict[str, Any]:
    p = DATA_DIR / "verification" / "scorecard.json"
    if not p.exists():
        raise HTTPException(status_code=503, detail="Verification scorecard not yet generated.")
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)
