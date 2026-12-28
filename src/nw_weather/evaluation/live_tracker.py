"""30-Day Live Forecast Archive Ledger & Real-Time Verification Engine.

Every time predict_7d.py runs, archive_forecast_snapshot() freezes a copy of the 7-day
forecast into data/predictions/ledger/pred_<YYYYMMDD_HHMM>.parquet.

score_live_ledger() compares all archived past forecasts against:
  1. Actual live IMD / IMD-AAI synoptic station observations (data/imd/imd_history.parquet)
  2. Latest observed 3-hourly analysis (data/observations/obs_3h.parquet)

Produces data/verification/live_ledger_report.json so we can verify model performance
day-by-day across the entire 30-day test month (ML Blend vs ECMWF IFS vs AIFS vs ICON vs GFS vs GEM).
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from nw_weather.config import DATA_DIR, ensure_dirs

logger = logging.getLogger(__name__)

LEDGER_DIR = DATA_DIR / "predictions" / "ledger"


def archive_forecast_snapshot(f3h: pd.DataFrame) -> str:
    """Freeze a live 7-day forecast run immutably into the permanent verification ledger."""
    ensure_dirs()
    LEDGER_DIR.mkdir(parents=True, exist_ok=True)
    init_utc = pd.to_datetime(f3h["init_time_utc"].iloc[0], utc=True)
    tag = init_utc.strftime("%Y%m%d_%H%M")
    out_path = LEDGER_DIR / f"pred_{tag}.parquet"
    if out_path.exists():
        logger.info("Frozen forecast snapshot %s already exists (immutable); skipping overwrite.", out_path.name)
        return tag

    keep = [
        "station_id",
        "name",
        "sub_region",
        "init_time_utc",
        "valid_time_utc",
        "ist_label",
        "lead_hours",
        "lead_day",
        "pred_t2m_mean",
        "pred_t2m_p10",
        "pred_t2m_p90",
        "pred_precip_3h",
        "pred_pop_3h",
        "pred_snow_3h_cm",
        "pred_ws10m_mean",
        "t2m_ens_mean",
        "t2m_clim_mean",
        "ecmwf_ifs_t2m",
        "ecmwf_aifs_t2m",
        "icon_t2m",
        "gfs_t2m",
        "gem_t2m",
        "ecmwf_ifs_precip_3h",
        "ecmwf_aifs_precip_3h",
        "icon_precip_3h",
        "gfs_precip_3h",
        "gem_precip_3h",
        "fog_risk",
        "cold_wave_alert",
        "weather_condition",
    ]
    cols = [c for c in keep if c in f3h.columns]
    f3h[cols].to_parquet(out_path, index=False)
    logger.info("Archived frozen forecast snapshot to %s (%d rows)", out_path.name, len(f3h))
    return tag


def score_live_ledger() -> dict[str, Any]:
    """Score all archived live forecasts against arrived observations & IMD/METAR readings."""
    ensure_dirs()
    LEDGER_DIR.mkdir(parents=True, exist_ok=True)

    ledger_files = sorted(LEDGER_DIR.glob("pred_*.parquet"))
    now_utc = datetime.now(timezone.utc)

    report: dict[str, Any] = {
        "generated_at_utc": now_utc.isoformat(),
        "archived_runs_count": len(ledger_files),
        "archived_runs": [p.stem.replace("pred_", "") for p in ledger_files],
        "obs_verification": {"n_matched": 0, "by_model": {}, "by_lead_day": {}},
        "imd_station_verification": {"n_matched": 0, "by_model": {}, "recent_matches": []},
    }

    if not ledger_files:
        out_path = DATA_DIR / "verification" / "live_ledger_report.json"
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report

    fc = pd.concat([pd.read_parquet(p) for p in ledger_files], ignore_index=True)
    fc["init_time_utc"] = pd.to_datetime(fc["init_time_utc"], utc=True)
    fc["valid_time_utc"] = pd.to_datetime(fc["valid_time_utc"], utc=True)

    model_cols = {
        "ml_blend": "pred_t2m_mean",
        "ecmwf_ifs": "ecmwf_ifs_t2m",
        "ecmwf_aifs": "ecmwf_aifs_t2m",
        "icon": "icon_t2m",
        "gfs": "gfs_t2m",
        "gem": "gem_t2m",
        "raw_ens_mean": "t2m_ens_mean",
        "climatology": "t2m_clim_mean",
    }

    # 1. Score against 3-hourly observations archive (obs_3h.parquet)
    obs_path = DATA_DIR / "observations" / "obs_3h.parquet"
    if obs_path.exists():
        obs = pd.read_parquet(obs_path)
        obs["valid_time_utc"] = pd.to_datetime(obs["valid_time_utc"], utc=True)
        m_obs = fc.merge(obs[["station_id", "valid_time_utc", "t2m_obs", "precip_3h_obs", "ws10m_obs"]], on=["station_id", "valid_time_utc"], how="inner")
        m_obs = m_obs[m_obs["t2m_obs"].notna()]
        report["obs_verification"]["n_matched"] = int(len(m_obs))
        if len(m_obs) >= 5:
            for name, col in model_cols.items():
                if col in m_obs.columns and m_obs[col].notna().sum() >= 5:
                    sub = m_obs[m_obs[col].notna()]
                    err = sub[col] - sub["t2m_obs"]
                    report["obs_verification"]["by_model"][name] = {
                        "rmse_c": round(float(np.sqrt(np.mean(err**2))), 3),
                        "mae_c": round(float(np.mean(np.abs(err))), 3),
                        "bias_c": round(float(np.mean(err)), 3),
                        "n": int(len(sub)),
                    }
            for day, grp in m_obs.groupby("lead_day"):
                if len(grp) >= 5:
                    err_ml = grp["pred_t2m_mean"] - grp["t2m_obs"]
                    err_ifs = grp["ecmwf_ifs_t2m"] - grp["t2m_obs"]
                    in_pi = (grp["t2m_obs"] >= grp["pred_t2m_p10"]) & (grp["t2m_obs"] <= grp["pred_t2m_p90"])
                    report["obs_verification"]["by_lead_day"][f"day_{int(day)}"] = {
                        "n": int(len(grp)),
                        "ml_rmse_c": round(float(np.sqrt(np.mean(err_ml**2))), 3),
                        "ifs_rmse_c": round(float(np.sqrt(np.mean(err_ifs.dropna()**2))), 3) if err_ifs.notna().any() else None,
                        "pi80_coverage": round(float(in_pi.mean()), 3),
                    }

    # 2. Score against real-world IMD / WMO / IEM Synoptic station readings
    #    Combines imd_history.parquet + station_truth_3h.parquet (overnight IEM/GHCNh catch-up!)
    st_frames: list[pd.DataFrame] = []
    st_truth_path = DATA_DIR / "observations" / "station_truth_3h.parquet"
    if st_truth_path.exists():
        stt = pd.read_parquet(st_truth_path)
        stt = stt[stt["st_t2m_c"].notna()].copy()
        if not stt.empty:
            st_frames.append(
                pd.DataFrame(
                    {
                        "station_id": stt["station_id"],
                        "valid_time_utc": pd.to_datetime(stt["valid_time"], utc=True),
                        "imd_current_temp_c": stt["st_t2m_c"].astype(float),
                        "imd_source": stt["st_source"].astype(str),
                        "_prio": 1,
                    }
                )
            )

    imd_hist_path = DATA_DIR / "imd" / "imd_history.parquet"
    if imd_hist_path.exists():
        imd = pd.read_parquet(imd_hist_path)
        imd = imd[imd["imd_current_temp_c"].notna()].copy()
        if not imd.empty:
            imd["obs_ts"] = pd.to_datetime(imd["imd_obs_time"], utc=True, errors="coerce")
            imd["obs_ts"] = imd["obs_ts"].fillna(pd.to_datetime(imd["fetched_at_utc"], utc=True))
            imd["valid_time_utc"] = imd["obs_ts"].dt.round("3h")
            imd["dt_min"] = (imd["obs_ts"] - imd["valid_time_utc"]).abs().dt.total_seconds() / 60.0
            imd = imd[imd["dt_min"] <= 60.0].sort_values("dt_min").drop_duplicates(subset=["station_id", "valid_time_utc"], keep="first")
            if not imd.empty:
                st_frames.append(
                    pd.DataFrame(
                        {
                            "station_id": imd["station_id"],
                            "valid_time_utc": imd["valid_time_utc"],
                            "imd_current_temp_c": imd["imd_current_temp_c"].astype(float),
                            "imd_source": imd["imd_source"].fillna("IMD/AAI METAR").astype(str),
                            "_prio": 2,
                        }
                    )
                )

    if st_frames:
        all_st = (
            pd.concat(st_frames, ignore_index=True)
            .sort_values(["station_id", "valid_time_utc", "_prio"])
            .drop_duplicates(subset=["station_id", "valid_time_utc"], keep="first")
        )
        m_imd = fc.merge(
            all_st[["station_id", "valid_time_utc", "imd_current_temp_c", "imd_source"]],
            on=["station_id", "valid_time_utc"],
            how="inner",
        )
        # Only verify genuine forward forecasts (valid_time > init_time)
        m_imd = m_imd[m_imd["valid_time_utc"] > m_imd["init_time_utc"]]
        report["imd_station_verification"]["n_matched"] = int(len(m_imd))
        if len(m_imd) >= 2:
            for name, col in model_cols.items():
                if col in m_imd.columns and m_imd[col].notna().sum() >= 2:
                    sub = m_imd[m_imd[col].notna()]
                    err = sub[col] - sub["imd_current_temp_c"]
                    report["imd_station_verification"]["by_model"][name] = {
                        "rmse_c": round(float(np.sqrt(np.mean(err**2))), 2),
                        "mae_c": round(float(np.mean(np.abs(err))), 2),
                        "bias_c": round(float(np.mean(err)), 2),
                        "n": int(len(sub)),
                    }
            recent = m_imd.sort_values(["valid_time_utc", "lead_hours"], ascending=[False, True]).head(25)
            report["imd_station_verification"]["recent_matches"] = [
                {
                    "station": str(r.name),
                    "ist_label": str(r.ist_label),
                    "lead_hours": int(r.lead_hours),
                    "imd_obs_c": round(float(r.imd_current_temp_c), 1),
                    "ml_pred_c": round(float(r.pred_t2m_mean), 1),
                    "ifs_pred_c": round(float(r.ecmwf_ifs_t2m), 1) if pd.notna(r.ecmwf_ifs_t2m) else None,
                    "err_c": round(float(r.pred_t2m_mean - r.imd_current_temp_c), 1),
                    "source": str(r.imd_source),
                }
                for r in recent.itertuples(index=False)
            ]

    # 3. Verify real-world rain/snow occurrence directly against METAR wxcodes (immune to ECMWF-proxy obs!)
    if st_truth_path.exists():
        stt_wx = pd.read_parquet(st_truth_path)
        if "st_wxcodes" in stt_wx.columns:
            stt_wx = stt_wx[stt_wx["st_wxcodes"].notna() & (stt_wx["st_wxcodes"].astype(str) != "")].copy()
            if not stt_wx.empty:
                stt_wx["valid_time_utc"] = pd.to_datetime(stt_wx["valid_time"], utc=True)
                stt_wx["obs_wet"] = stt_wx["st_wxcodes"].astype(str).str.contains("RA|TS|DZ|SN|SH|GR", na=False).astype(int)
                mw = fc.merge(stt_wx[["station_id", "valid_time_utc", "obs_wet"]], on=["station_id", "valid_time_utc"], how="inner")
                mw = mw[mw["valid_time_utc"] > mw["init_time_utc"]]
                if len(mw) >= 10:
                    y_w = mw["obs_wet"].to_numpy()
                    wx_res: dict[str, Any] = {"n_matched": int(len(mw)), "n_obs_wet": int(y_w.sum()), "by_model": {}}
                    for mname, pcol in [
                        ("ml_blend", "pred_precip_3h"),
                        ("ecmwf_aifs", "ecmwf_aifs_precip_3h"),
                        ("ecmwf_ifs", "ecmwf_ifs_precip_3h"),
                        ("icon", "icon_precip_3h"),
                        ("gfs", "gfs_precip_3h"),
                        ("gem", "gem_precip_3h"),
                    ]:
                        if pcol in mw.columns and mw[pcol].notna().sum() >= 10:
                            ok = mw[pcol].notna()
                            yp = (mw.loc[ok, pcol].to_numpy() >= 0.2).astype(int)
                            yt = y_w[ok]
                            hits = int(((yt == 1) & (yp == 1)).sum())
                            fa = int(((yt == 0) & (yp == 1)).sum())
                            den = int(((yt == 1) | (yp == 1)).sum())
                            wx_res["by_model"][mname] = {
                                "csi": round(hits / den, 3) if den > 0 else 0.0,
                                "false_alarms": fa,
                                "hits": hits,
                                "n": int(ok.sum()),
                            }
                    report["metar_wx_verification"] = wx_res

    out_path = DATA_DIR / "verification" / "live_ledger_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info(
        "Live ledger scored: %d runs archived, %d obs matches, %d IMD station matches",
        report["archived_runs_count"],
        report["obs_verification"]["n_matched"],
        report["imd_station_verification"]["n_matched"],
    )
    return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    rep = score_live_ledger()
    print(json.dumps(rep, indent=2))
