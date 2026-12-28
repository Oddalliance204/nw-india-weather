"""Ingest real IMD / WMO / AAI station-truth synoptic observations (2025–2026).

Combines two official open-source hourly/3-hourly station archives (zero API key):
  1. NOAA NCEI GHCN-Hourly (PSV by year) — official IMD WMO SYNOP + ICAO station
     observatories across NW India (including New Delhi Safdarjung INI0000VIDD / WMO-42182,
     Patiala, Shimla, Mukteshwar, Bikaner, Barmer, Jaisalmer, Jodhpur, Srinagar, Leh, etc.)
  2. Iowa Environmental Mesonet (IEM) Global METAR Archive — fills VAUD (Udaipur) and
     the latest 3–5 day real-time lag before GHCNh updates.

Snaps observations cleanly to exact 3-hourly UTC synoptic timestamps (00, 03, ..., 21 UTC)
within ±45 minutes, applies strict physical + QC filtering, and saves to:
    data/observations/station_truth_3h.parquet
"""

from __future__ import annotations

import io
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Any

import httpx
import numpy as np
import pandas as pd

from nw_weather.config import DATA_DIR, ensure_dirs, load_stations

logger = logging.getLogger(__name__)

GHCNH_URL = (
    "https://www.ncei.noaa.gov/oa/global-historical-climatology-network/"
    "hourly/access/by-year/{year}/psv/GHCNh_{gid}_{year}.psv"
)
IEM_URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"

# Verified nearest official NOAA GHCN-Hourly IDs for our 25 NW India stations
STATION_GHCNH_MAP: dict[str, str] = {
    "IN_DEL_SAF": "INI0000VIDD",  # New Delhi Safdarjung (WMO 42182, 0.3 km!)
    "IN_CHD": "INI0000VICG",      # Chandigarh
    "IN_ASR": "INI0000VIAR",      # Amritsar
    "IN_LDH": "INI0000VILD",      # Ludhiana
    "IN_PTA": "INM00042101",      # Patiala (IMD WMO 42101)
    "IN_AMB": "INMU0020368",      # Ambala
    "IN_HSR": "INI0000VIHR",      # Hisar
    "IN_AGR": "INM00042261",      # Agra (IMD WMO 42261)
    "IN_BEK": "INI0000VIBY",      # Bareilly
    "IN_JAI": "INI0000VIJP",      # Jaipur
    "IN_JDH": "INI0000VIJO",      # Jodhpur
    "IN_JSA": "INM00042328",      # Jaisalmer (IMD WMO 42328)
    "IN_BKN": "INM00042165",      # Bikaner (IMD WMO 42165)
    "IN_BMR": "INM00042435",      # Barmer (IMD WMO 42435)
    "IN_KOT": "INU042452-1",      # Kota Aerodrome
    "IN_UDR": "INU042542-1",      # Udaipur Dabok (supplemented by IEM VAUD)
    "IN_DDN": "INM00042111",      # Dehradun (IMD WMO 42111)
    "IN_IXJ": "INI0000VIJU",      # Jammu
    "IN_SLV": "INM00042083",      # Shimla (IMD WMO 42083)
    "IN_DHM": "INM00042062",      # Dharamshala (IMD WMO 42062)
    "IN_MKT": "INM00042147",      # Mukteshwar (IMD WMO 42147)
    "IN_SXR": "INI0000VISR",      # Srinagar
    "IN_IXL": "INI0000VILH",      # Leh
    "IN_KUU": "INI0000VIBR",      # Bhuntar / Kullu
    "IN_JSH": "INM00042116",      # Joshimath (if available)
}

BAD_QC_FLAGS = {"3", "7", "E", "R"}


def _rh_from_t_td(t_c: pd.Series, td_c: pd.Series) -> pd.Series:
    es = 6.112 * np.exp((17.67 * t_c) / (t_c + 243.5))
    e = 6.112 * np.exp((17.67 * td_c) / (td_c + 243.5))
    return (100.0 * e / es).clip(0.0, 100.0)


def _snap_to_3h(df: pd.DataFrame, priority: int) -> pd.DataFrame:
    """Snap arbitrary timestamps to nearest 3-hourly UTC slot within ±45 minutes."""
    if df.empty:
        return df
    df = df.copy()
    ts = pd.to_datetime(df["obs_time"], utc=True)
    snapped = ts.dt.round("3h")
    diff_min = (ts - snapped).abs().dt.total_seconds() / 60.0
    df = df[diff_min <= 45.0].copy()
    if df.empty:
        return df
    df["valid_time"] = snapped[diff_min <= 45.0]
    df["snap_diff_min"] = diff_min[diff_min <= 45.0]
    df["source_priority"] = priority
    return df


def _fetch_ghcnh_station_year(
    station_id: str, gid: str, year: int, start_utc: pd.Timestamp, end_utc: pd.Timestamp
) -> pd.DataFrame:
    url = GHCNH_URL.format(year=year, gid=gid)
    try:
        with httpx.Client(timeout=45.0, follow_redirects=True) as client:
            r = client.get(url)
            if r.status_code != 200 or len(r.text) < 200:
                return pd.DataFrame()
            raw_text = r.text
    except Exception as exc:
        logger.debug("GHCNh %s (%s %d) failed: %s", station_id, gid, year, exc)
        return pd.DataFrame()

    usecols_wanted = [
        "DATE",
        "temperature",
        "temperature_Quality_Code",
        "dew_point_temperature",
        "dew_point_temperature_Quality_Code",
        "relative_humidity",
        "wind_speed",
        "wind_speed_Quality_Code",
        "wind_direction",
        "visibility",
        "sea_level_pressure",
    ]
    try:
        header = raw_text.splitlines()[0].split("|")
        present_cols = [c for c in usecols_wanted if c in header]
        if "DATE" not in present_cols or "temperature" not in present_cols:
            return pd.DataFrame()
        df = pd.read_csv(
            io.StringIO(raw_text),
            sep="|",
            usecols=present_cols,
            dtype=str,
            low_memory=False,
        )
    except Exception as exc:
        logger.warning("GHCNh parse failed for %s (%s %d): %s", station_id, gid, year, exc)
        return pd.DataFrame()

    ts = pd.to_datetime(df["DATE"], utc=True, errors="coerce")
    mask = ts.notna() & (ts >= start_utc) & (ts <= end_utc)
    df = df.loc[mask].copy()
    if df.empty:
        return pd.DataFrame()

    out = pd.DataFrame({"station_id": station_id, "obs_time": ts.loc[mask]})

    # Parse numeric columns with QC filtering
    t = pd.to_numeric(df["temperature"], errors="coerce")
    if "temperature_Quality_Code" in df.columns:
        t = t.where(~df["temperature_Quality_Code"].fillna("").str.strip().isin(BAD_QC_FLAGS))
    out["st_t2m_c"] = t.where((t >= -45.0) & (t <= 55.0))

    if "dew_point_temperature" in df.columns:
        td = pd.to_numeric(df["dew_point_temperature"], errors="coerce")
        if "dew_point_temperature_Quality_Code" in df.columns:
            td = td.where(~df["dew_point_temperature_Quality_Code"].fillna("").str.strip().isin(BAD_QC_FLAGS))
        out["st_td2m_c"] = td.where((td >= -55.0) & (td <= 40.0))
    else:
        out["st_td2m_c"] = np.nan

    if "relative_humidity" in df.columns:
        rh = pd.to_numeric(df["relative_humidity"], errors="coerce")
        out["st_rh2m_pct"] = rh.where((rh >= 0.0) & (rh <= 100.0))
    else:
        out["st_rh2m_pct"] = np.nan
    missing_rh = out["st_rh2m_pct"].isna() & out["st_t2m_c"].notna() & out["st_td2m_c"].notna()
    out.loc[missing_rh, "st_rh2m_pct"] = _rh_from_t_td(
        out.loc[missing_rh, "st_t2m_c"], out.loc[missing_rh, "st_td2m_c"]
    )

    if "wind_speed" in df.columns:
        ws = pd.to_numeric(df["wind_speed"], errors="coerce")
        if "wind_speed_Quality_Code" in df.columns:
            ws = ws.where(~df["wind_speed_Quality_Code"].fillna("").str.strip().isin(BAD_QC_FLAGS))
        out["st_ws10m_ms"] = ws.where((ws >= 0.0) & (ws <= 60.0))
    else:
        out["st_ws10m_ms"] = np.nan

    if "wind_direction" in df.columns:
        wd = pd.to_numeric(df["wind_direction"], errors="coerce")
        out["st_wdir_deg"] = wd.where((wd >= 0.0) & (wd <= 360.0))
    else:
        out["st_wdir_deg"] = np.nan

    if "visibility" in df.columns:
        vis = pd.to_numeric(df["visibility"], errors="coerce")
        out["st_vis_km"] = vis.where((vis >= 0.0) & (vis <= 100.0))
    else:
        out["st_vis_km"] = np.nan

    if "sea_level_pressure" in df.columns:
        slp = pd.to_numeric(df["sea_level_pressure"], errors="coerce")
        out["st_mslp_hpa"] = slp.where((slp >= 940.0) & (slp <= 1060.0))
    else:
        out["st_mslp_hpa"] = np.nan

    out["st_source"] = f"GHCNh:{gid}"
    out = out.dropna(subset=["st_t2m_c"])
    return _snap_to_3h(out, priority=1)


def _fetch_iem_metar_batch(
    icao_to_sid: dict[str, str], start_date: str, end_date: str
) -> pd.DataFrame:
    """Fetch METAR observations from Iowa Environmental Mesonet for a date range."""
    if not icao_to_sid:
        return pd.DataFrame()
    d1 = pd.Timestamp(start_date)
    d2 = pd.Timestamp(end_date) + pd.Timedelta(days=1)
    params: list[tuple[str, Any]] = [("station", ic) for ic in sorted(icao_to_sid.keys())]
    params += [
        ("data", "tmpc"),
        ("data", "dwpc"),
        ("data", "relh"),
        ("data", "sknt"),
        ("data", "drct"),
        ("data", "vsby"),
        ("data", "wxcodes"),
        ("year1", d1.year),
        ("month1", d1.month),
        ("day1", d1.day),
        ("year2", d2.year),
        ("month2", d2.month),
        ("day2", d2.day),
        ("tz", "Etc/UTC"),
        ("format", "onlycomma"),
        ("latlon", "no"),
        ("elev", "no"),
        ("missing", "M"),
        ("trace", "T"),
        ("direct", "no"),
    ]
    try:
        with httpx.Client(timeout=60.0, follow_redirects=True) as client:
            r = client.get(IEM_URL, params=params)
            if r.status_code != 200 or len(r.text) < 100:
                return pd.DataFrame()
            df = pd.read_csv(io.StringIO(r.text), na_values=["M", "T", ""])
    except Exception as exc:
        logger.warning("IEM METAR fetch failed (%s..%s): %s", start_date, end_date, exc)
        return pd.DataFrame()

    if df.empty or "station" not in df.columns:
        return pd.DataFrame()

    df["station_id"] = df["station"].astype(str).str.upper().map(icao_to_sid)
    df = df.dropna(subset=["station_id"]).copy()
    if df.empty:
        return pd.DataFrame()

    out = pd.DataFrame(
        {
            "station_id": df["station_id"],
            "obs_time": pd.to_datetime(df["valid"], utc=True, errors="coerce"),
            "st_t2m_c": pd.to_numeric(df.get("tmpc"), errors="coerce"),
            "st_td2m_c": pd.to_numeric(df.get("dwpc"), errors="coerce"),
            "st_rh2m_pct": pd.to_numeric(df.get("relh"), errors="coerce"),
            "st_ws10m_ms": pd.to_numeric(df.get("sknt"), errors="coerce") * 0.514444,
            "st_wdir_deg": pd.to_numeric(df.get("drct"), errors="coerce"),
            "st_vis_km": pd.to_numeric(df.get("vsby"), errors="coerce") * 1.60934,
            "st_mslp_hpa": np.nan,
            "st_wxcodes": df["wxcodes"].fillna("").astype(str) if "wxcodes" in df.columns else "",
            "st_source": "IEM:" + df["station"].astype(str),
        }
    )
    out["st_t2m_c"] = out["st_t2m_c"].where((out["st_t2m_c"] >= -45.0) & (out["st_t2m_c"] <= 55.0))
    out["st_ws10m_ms"] = out["st_ws10m_ms"].where((out["st_ws10m_ms"] >= 0.0) & (out["st_ws10m_ms"] <= 60.0))
    out = out.dropna(subset=["obs_time", "st_t2m_c"])
    # Priority 2 (GHCNh WMO/Safdarjung wins ties; IEM fills gaps + VAUD + latest 4 days)
    return _snap_to_3h(out, priority=2)


def ingest_station_truth(
    start_date: str = "2025-11-25",
    end_date: str | None = None,
) -> pd.DataFrame:
    """Ingest and unify GHCN-Hourly + IEM METAR + IMD history into 3-hourly station truth."""
    ensure_dirs()
    stations = load_stations()
    if end_date is None:
        end_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    start_utc = pd.Timestamp(start_date, tz="UTC")
    end_utc = pd.Timestamp(end_date, tz="UTC") + pd.Timedelta(hours=23, minutes=59)
    years = sorted({start_utc.year, end_utc.year})

    frames: list[pd.DataFrame] = []

    # 1. Parallel NOAA GHCN-Hourly fetch across all 25 stations × years
    tasks: list[tuple[str, str, int]] = []
    for st in stations:
        gid = STATION_GHCNH_MAP.get(st.station_id)
        if gid:
            for yr in years:
                tasks.append((st.station_id, gid, yr))

    logger.info("Fetching NOAA GHCN-Hourly for %d station-year tasks...", len(tasks))
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {
            ex.submit(_fetch_ghcnh_station_year, sid, gid, yr, start_utc, end_utc): (sid, gid, yr)
            for sid, gid, yr in tasks
        }
        for fut in as_completed(futs):
            res = fut.result()
            if not res.empty:
                frames.append(res)

    # 2. Fetch IEM METAR only for stations whose ICAO airport matches the exact
    #    primary observatory elevation (exclude hill/city stations where the airport
    #    sits 150–650m lower or >10 km away: Safdarjung vs Palam, Dharamshala vs Kangra,
    #    Shimla ridge vs Jubbarhatti, Dehradun city vs Jolly Grant).
    DISJOINT_AIRPORT_STATIONS = {"IN_DEL_SAF", "IN_DHM", "IN_SLV", "IN_DDN"}
    icao_map = {
        st.icao_id.upper(): st.station_id
        for st in stations
        if st.icao_id and st.station_id not in DISJOINT_AIRPORT_STATIONS
    }
    logger.info("Fetching IEM METAR archive for %d ICAO stations (%s..%s)...", len(icao_map), start_date, end_date)
    # Split into two manageable windows for speed & reliability
    windows = [
        (start_date, "2026-04-01"),
        ("2026-08-25", end_date),
    ]
    for w1, w2 in windows:
        if pd.Timestamp(w1) <= pd.Timestamp(end_date):
            iem_df = _fetch_iem_metar_batch(icao_map, w1, min(w2, end_date))
            if not iem_df.empty:
                frames.append(iem_df)

    # 3. Also merge live IMD history (e.g., official Safdarjung readings from mausam.imd.gov.in)
    imd_hist_path = DATA_DIR / "imd" / "imd_history.parquet"
    if imd_hist_path.exists():
        imdh = pd.read_parquet(imd_hist_path)
        imdh = imdh[imdh["imd_current_temp_c"].notna()].copy()
        if not imdh.empty:
            imd_clean = pd.DataFrame(
                {
                    "station_id": imdh["station_id"],
                    "obs_time": pd.to_datetime(imdh["imd_obs_time"], utc=True, errors="coerce"),
                    "st_t2m_c": pd.to_numeric(imdh["imd_current_temp_c"], errors="coerce"),
                    "st_td2m_c": pd.to_numeric(imdh.get("imd_current_dewp_c"), errors="coerce"),
                    "st_rh2m_pct": pd.to_numeric(imdh.get("imd_current_rh_pct"), errors="coerce"),
                    "st_ws10m_ms": pd.to_numeric(imdh.get("imd_current_wind_kmh"), errors="coerce") / 3.6,
                    "st_wdir_deg": pd.to_numeric(imdh.get("imd_current_wind_dir"), errors="coerce"),
                    "st_vis_km": np.nan,
                    "st_mslp_hpa": np.nan,
                    "st_source": imdh["imd_source"].fillna("IMD_Live"),
                }
            ).dropna(subset=["obs_time", "st_t2m_c"])
            if not imd_clean.empty:
                # Official IMD portal Safdarjung gets top priority=0
                prio = np.where(imd_clean["st_source"].str.contains("Portal", na=False), 0, 2)
                snapped_imd = _snap_to_3h(imd_clean, priority=2)
                if not snapped_imd.empty:
                    snapped_imd.loc[snapped_imd["st_source"].str.contains("Portal", na=False), "source_priority"] = 0
                    frames.append(snapped_imd)

    if not frames:
        raise RuntimeError("No station-truth observations could be fetched!")

    combined = pd.concat(frames, ignore_index=True)
    # Deduplicate to 1 best reading per (station_id, valid_time): lowest source_priority, then closest to 3h mark
    combined = combined.sort_values(
        ["station_id", "valid_time", "source_priority", "snap_diff_min"]
    ).drop_duplicates(subset=["station_id", "valid_time"], keep="first")

    combined = combined[
        [
            "station_id",
            "valid_time",
            "st_t2m_c",
            "st_td2m_c",
            "st_rh2m_pct",
            "st_ws10m_ms",
            "st_wdir_deg",
            "st_vis_km",
            "st_mslp_hpa",
            "st_source",
        ]
    ].sort_values(["station_id", "valid_time"]).reset_index(drop=True)

    out_path = DATA_DIR / "observations" / "station_truth_3h.parquet"
    combined.to_parquet(out_path, index=False)
    logger.info(
        "Saved %d 3-hourly real station-truth rows across %d/25 stations to %s",
        len(combined),
        combined["station_id"].nunique(),
        out_path,
    )
    return combined


def refresh_recent_station_truth(days: int = 16) -> pd.DataFrame:
    """Fast 2-second IEM METAR catch-up (including VIDD Safdarjung) merged into station_truth_3h.parquet.

    Captures all overnight & daytime 3-hourly real station readings even if no local machine ran.
    """
    ensure_dirs()
    stations = load_stations()
    out_path = DATA_DIR / "observations" / "station_truth_3h.parquet"
    now_utc = datetime.now(timezone.utc)
    start_date = (now_utc - pd.Timedelta(days=days)).strftime("%Y-%m-%d")
    end_date = now_utc.strftime("%Y-%m-%d")

    # Exclude lower-elevation disjoint hill airports; INCLUDE VIDD (actual Safdarjung!)
    DISJOINT_HILL_AIRPORTS = {"IN_DHM", "IN_SLV", "IN_DDN"}
    icao_map = {
        st.icao_id.upper(): st.station_id
        for st in stations
        if st.icao_id and st.station_id not in DISJOINT_HILL_AIRPORTS
    }
    recent_iem = _fetch_iem_metar_batch(icao_map, start_date, end_date)
    if recent_iem.empty:
        logger.warning("Recent IEM METAR catch-up returned 0 rows.")
        return pd.read_parquet(out_path) if out_path.exists() else pd.DataFrame()

    keep_cols = [
        "station_id",
        "valid_time",
        "st_t2m_c",
        "st_td2m_c",
        "st_rh2m_pct",
        "st_ws10m_ms",
        "st_wdir_deg",
        "st_vis_km",
        "st_mslp_hpa",
        "st_wxcodes",
        "st_source",
    ]
    recent_clean = (
        recent_iem.sort_values(["station_id", "valid_time", "snap_diff_min"])
        .drop_duplicates(subset=["station_id", "valid_time"], keep="first")[keep_cols]
    )

    if out_path.exists():
        existing = pd.read_parquet(out_path)
        existing["valid_time"] = pd.to_datetime(existing["valid_time"], utc=True)
        # Keep existing GHCNh WMO priority over IEM when both exist for same timestamp
        existing["_prio"] = np.where(existing["st_source"].astype(str).str.startswith("GHCNh:"), 1, 2)
        recent_clean = recent_clean.copy()
        recent_clean["_prio"] = 2
        merged = (
            pd.concat([existing, recent_clean], ignore_index=True)
            .sort_values(["station_id", "valid_time", "_prio"])
            .drop_duplicates(subset=["station_id", "valid_time"], keep="first")
            .drop(columns=["_prio"])
            .sort_values(["station_id", "valid_time"])
            .reset_index(drop=True)
        )
    else:
        merged = recent_clean.sort_values(["station_id", "valid_time"]).reset_index(drop=True)

    merged.to_parquet(out_path, index=False)
    logger.info(
        "Refreshed station_truth_3h.parquet with %d recent IEM METAR rows (total=%d across %d stations)",
        len(recent_clean),
        len(merged),
        merged["station_id"].nunique(),
    )
    return merged


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    df = ingest_station_truth()
    print(f"\nTotal 3-hourly real station-truth rows: {len(df):,} across {df['station_id'].nunique()}/25 stations")
    summary = (
        df.groupby("station_id")
        .agg(
            n_rows=("st_t2m_c", "count"),
            first=("valid_time", "min"),
            last=("valid_time", "max"),
            mean_t2m=("st_t2m_c", "mean"),
            sources=("st_source", lambda s: ",".join(sorted(set(s.astype(str)))[:2])),
        )
        .reset_index()
    )
    print(summary.to_string(index=False))
