"""Live IMD & Indian Synoptic (IMD/AAI METAR) major-city temperature client.

Combines three open/official layers cleanly in priority order:
  1. Official IMD API Gateway (if IMD_API_KEY env var is configured)
  2. Official IMD Public Portal (`https://mausam.imd.gov.in/` live city weather ticker)
  3. Real-Time Indian Airport METAR Network (IMD/AAI synoptic observatories via
     `https://aviationweather.gov/api/data/metar?format=json`) — provides official
     30-min/hourly observed temperature, dewpoint, wind, and sky weather across NW India.

Caches responses in Parquet and archives every snapshot for live bias tracking & verification.
"""

from __future__ import annotations

import logging
import os
import re
from datetime import datetime, timezone
from typing import Any

import httpx
import numpy as np
import pandas as pd

from nw_weather.config import DATA_DIR, ensure_dirs, load_stations

logger = logging.getLogger(__name__)

METAR_URL = "https://aviationweather.gov/api/data/metar"
IMD_PORTAL_URL = "https://mausam.imd.gov.in/"
IMD_GATEWAY_CITY_URL = "https://api.imd.gov.in/api/v1/cityforecast"


def _to_float(val: Any) -> float:
    if val is None:
        return np.nan
    s = str(val).strip()
    if s in {"", "NA", "N/A", "null", "None", "--", "-", "-999", "999"}:
        return np.nan
    try:
        v = float(s)
        return np.nan if (v <= -99 or v >= 999) else v
    except ValueError:
        return np.nan


def _rh_from_t_td(t_c: float, td_c: float) -> float:
    if np.isnan(t_c) or np.isnan(td_c):
        return np.nan
    es = 6.112 * np.exp((17.67 * t_c) / (t_c + 243.5))
    e = 6.112 * np.exp((17.67 * td_c) / (td_c + 243.5))
    return float(np.clip(100.0 * e / es, 0.0, 100.0))


def _fetch_imd_portal_ticker(client: httpx.Client) -> dict[str, dict[str, Any]]:
    """Parse live city cards from the public IMD mausam.imd.gov.in homepage."""
    parsed: dict[str, dict[str, Any]] = {}
    try:
        r = client.get(IMD_PORTAL_URL, timeout=15.0)
        if r.status_code != 200:
            return parsed
        html = r.text
        # Match blocks like: New Delhi-Safdarjung ... 21.2 o C ... 77% ... 5.6 Km/h
        pattern = re.compile(
            r'city_weather\.php\?id=(\d+)[^>]*>([^<]+)<.*?(\-?\d+(?:\.\d+)?)\s*(?:<sup>o</sup>|&deg;|°)\s*C.*?(?:(\d+)\s*%)?.*?(?:(\d+(?:\.\d+)?)\s*Km/h)?',
            re.I | re.S,
        )
        for m in pattern.finditer(html):
            wid, cname, temp_s, rh_s, wind_s = m.groups()
            parsed[wid.strip()] = {
                "imd_station_name": re.sub(r"\s+", " ", cname).strip(),
                "imd_current_temp_c": _to_float(temp_s),
                "imd_current_rh_pct": _to_float(rh_s),
                "imd_current_wind_kmh": _to_float(wind_s),
                "imd_source": "IMD Mausam Portal",
            }
        # Also parse explicit New Delhi-Safdarjung ticker text if href pattern differs
        idx = html.find("New Delhi-Safdarjung")
        if idx >= 0 and "42182" not in parsed:
            chunk = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html[idx : idx + 700]))
            mt = re.search(r"(\-?\d+(?:\.\d+)?)\s*o\s*C", chunk)
            mrh = re.search(r"(\d+)\s*%", chunk)
            mw = re.search(r"(\d+(?:\.\d+)?)\s*Km/h", chunk, re.I)
            if mt:
                parsed["42182"] = {
                    "imd_station_name": "New Delhi-Safdarjung",
                    "imd_current_temp_c": _to_float(mt.group(1)),
                    "imd_current_rh_pct": _to_float(mrh.group(1)) if mrh else np.nan,
                    "imd_current_wind_kmh": _to_float(mw.group(1)) if mw else np.nan,
                    "imd_source": "IMD Mausam Portal",
                }
    except Exception as exc:
        logger.warning("IMD Mausam portal parse skipped: %s", exc)
    return parsed


def _fetch_metar_network(client: httpx.Client, icao_ids: list[str]) -> dict[str, dict[str, Any]]:
    """Fetch live IMD/AAI synoptic airport METAR observations in one JSON call."""
    out: dict[str, dict[str, Any]] = {}
    clean_ids = sorted({i.strip().upper() for i in icao_ids if i and i.strip()})
    if not clean_ids:
        return out
    try:
        r = client.get(METAR_URL, params={"ids": ",".join(clean_ids), "format": "json"}, timeout=15.0)
        if r.status_code != 200:
            return out
        for rec in r.json():
            icao = str(rec.get("icaoId", "")).upper()
            if not icao:
                continue
            t_c = _to_float(rec.get("temp"))
            td_c = _to_float(rec.get("dewp"))
            wspd_kt = _to_float(rec.get("wspd"))
            wspd_kmh = wspd_kt * 1.852 if not np.isnan(wspd_kt) else np.nan
            out[icao] = {
                "imd_station_name": rec.get("name") or icao,
                "imd_current_temp_c": t_c,
                "imd_current_dewp_c": td_c,
                "imd_current_rh_pct": _rh_from_t_td(t_c, td_c),
                "imd_current_wind_kmh": round(wspd_kmh, 1) if not np.isnan(wspd_kmh) else np.nan,
                "imd_current_wind_dir": str(rec.get("wdir")) if rec.get("wdir") is not None else None,
                "imd_current_weather": rec.get("wxString") or rec.get("cover") or "Clear",
                "imd_obs_time": rec.get("reportTime"),
                "imd_raw_metar": rec.get("rawOb"),
                "imd_source": "IMD/AAI Synoptic METAR",
            }
    except Exception as exc:
        logger.warning("Live METAR fetch failed: %s", exc)
    return out


def _fetch_imd_gateway(client: httpx.Client) -> dict[str, dict[str, Any]]:
    """Optional authenticated IMD API Gateway feed when IMD_API_KEY env var is set."""
    token = os.getenv("IMD_API_KEY", "").strip()
    if not token:
        return {}
    out: dict[str, dict[str, Any]] = {}
    try:
        r = client.get(
            IMD_GATEWAY_CITY_URL,
            headers={"Authorization": f"Bearer {token}"},
            timeout=15.0,
        )
        if r.status_code == 200:
            payload = r.json()
            recs = payload if isinstance(payload, list) else payload.get("data", [])
            for rec in recs:
                sid = str(rec.get("Station_Code") or rec.get("Station Id") or "").strip()
                if sid:
                    out[sid] = rec
    except Exception as exc:
        logger.warning("IMD API gateway fetch failed: %s", exc)
    return out


def fetch_imd_snapshot() -> pd.DataFrame:
    """Fetch live IMD + IMD/AAI synoptic city observations across all 25 NW India stations."""
    ensure_dirs()
    stations = load_stations()
    now_utc = datetime.now(timezone.utc)

    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) NW-Weather-AI/0.1"}
    with httpx.Client(headers=headers, follow_redirects=True) as client:
        gw_map = _fetch_imd_gateway(client)
        portal_map = _fetch_imd_portal_ticker(client)
        metar_map = _fetch_metar_network(client, [s.icao_id for s in stations if s.icao_id])

    rows: list[dict[str, Any]] = []
    for st in stations:
        gw = gw_map.get(st.imd_id, {})
        port = portal_map.get(st.imd_id, {})
        met = metar_map.get(st.icao_id.upper(), {}) if st.icao_id else {}

        # Priority: Exact-timestamped IMD/AAI Synoptic METAR (e.g. VIDD Safdarjung)
        # -> IMD Mausam Portal ticker (fallback only, since portal ticker can lag hours)
        cur_temp = met.get("imd_current_temp_c", np.nan)
        source = met.get("imd_source") if not np.isnan(cur_temp) else None
        obs_time = met.get("imd_obs_time")
        if np.isnan(cur_temp):
            cur_temp = port.get("imd_current_temp_c", np.nan)
            source = port.get("imd_source") if not np.isnan(cur_temp) else None
            obs_time = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")

        cur_rh = met.get("imd_current_rh_pct", np.nan)
        if np.isnan(cur_rh):
            cur_rh = port.get("imd_current_rh_pct", np.nan)

        cur_wind = met.get("imd_current_wind_kmh", np.nan)
        if np.isnan(cur_wind):
            cur_wind = port.get("imd_current_wind_kmh", np.nan)

        row: dict[str, Any] = {
            "fetched_at_utc": now_utc,
            "station_id": st.station_id,
            "name": st.name,
            "state": st.state,
            "sub_region": st.sub_region,
            "imd_id": st.imd_id,
            "icao_id": st.icao_id,
            "is_major_city": st.is_major_city,
            "imd_source": source or "Pending Live Station Feed",
            "imd_station_name": met.get("imd_station_name") or port.get("imd_station_name") or st.name,
            "imd_obs_time": obs_time or now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "imd_current_temp_c": cur_temp,
            "imd_current_dewp_c": met.get("imd_current_dewp_c", np.nan),
            "imd_current_rh_pct": cur_rh,
            "imd_current_wind_kmh": cur_wind,
            "imd_current_wind_dir": met.get("imd_current_wind_dir"),
            "imd_current_weather": met.get("imd_current_weather") or gw.get("Todays_Forecast"),
            "imd_today_max_c": _to_float(gw.get("Today_Max_temp")),
            "imd_today_min_c": _to_float(gw.get("Today_Min_temp")),
            "imd_max_departure_c": _to_float(gw.get("Today_Max_Departure_from_Normal")),
            "imd_past_24h_rain_mm": _to_float(gw.get("Past_24_hrs_Rainfall")),
            "imd_day1_max_c": _to_float(gw.get("Todays_Forecast_Max_Temp")),
            "imd_day1_min_c": _to_float(gw.get("Todays_Forecast_Min_temp")),
            "imd_day1_desc": gw.get("Todays_Forecast"),
        }
        rows.append(row)

    df = pd.DataFrame(rows)
    latest_path = DATA_DIR / "imd" / "imd_live_latest.parquet"
    history_path = DATA_DIR / "imd" / "imd_history.parquet"

    # Protect existing cache: never overwrite valid live readings if network fetch returned zero live temps
    if df["imd_current_temp_c"].notna().sum() == 0 and latest_path.exists():
        logger.warning("IMD live fetch returned 0 live temps; preserving existing cached snapshot.")
        return pd.read_parquet(latest_path)

    df.to_parquet(latest_path, index=False)

    if history_path.exists():
        hist = pd.read_parquet(history_path)
        pd.concat([hist, df], ignore_index=True).to_parquet(history_path, index=False)
    else:
        df.to_parquet(history_path, index=False)

    return df


def load_cached_imd(max_age_minutes: int = 30) -> pd.DataFrame:
    latest_path = DATA_DIR / "imd" / "imd_live_latest.parquet"
    if latest_path.exists():
        df = pd.read_parquet(latest_path)
        if not df.empty and "fetched_at_utc" in df.columns:
            fetched = pd.to_datetime(df["fetched_at_utc"].iloc[0], utc=True)
            age_min = (datetime.now(timezone.utc) - fetched.to_pydatetime()).total_seconds() / 60.0
            if age_min <= max_age_minutes:
                return df
    try:
        return fetch_imd_snapshot()
    except Exception as exc:
        logger.warning("IMD refresh failed, falling back to cache: %s", exc)
        return pd.read_parquet(latest_path) if latest_path.exists() else pd.DataFrame()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    df = fetch_imd_snapshot()
    live_cnt = df["imd_current_temp_c"].notna().sum()
    print(f"Live IMD/Synoptic observations fetched: {live_cnt}/{len(df)} stations")
    print(
        df[df["imd_current_temp_c"].notna()][
            ["station_id", "name", "imd_current_temp_c", "imd_current_rh_pct", "imd_current_wind_kmh", "imd_source"]
        ].to_string(index=False)
    )
