"""Daily IMD/WMO District Extremes collector (recorded Tmin, Tmax, 24h Rain) + Tweet generator.

Pulls official IMD synoptic observatory reports transmitted via WMO GTS (publicly mirrored at
Ogimet `gsynres` — zero auth, zero captcha, 100+ NW India stations in a single HTTP request).
Maps every station to its exact Survey-of-India State/UT via `data/static/india_states.geojson`
point-in-polygon, archives history daily, and generates <=280-char copy/auto-tweet-ready summaries.
"""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

from nw_weather.config import DATA_DIR, ensure_dirs

logger = logging.getLogger(__name__)

OGIMET_URL = "https://www.ogimet.com/cgi-bin/gsynres"
EXTREMES_JSON_PATH = DATA_DIR / "imd" / "daily_extremes_latest.json"
EXTREMES_HIST_PATH = DATA_DIR / "imd" / "daily_extremes_history.parquet"
ARCHIVE_BY_STATE_DIR = DATA_DIR / "imd" / "archive_by_state"
TWEETS_DIR = DATA_DIR / "imd" / "tweets"


def state_slug(state_name: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", state_name).strip("_")


def write_state_csv_archives(merged_df: pd.DataFrame) -> dict[str, int]:
    """Write human-readable per-state CSV archives sorted newest date first."""
    ARCHIVE_BY_STATE_DIR.mkdir(parents=True, exist_ok=True)
    col_map = {
        "obs_date": "Date",
        "station_name": "Station",
        "wmo_id": "WMO_ID",
        "elev_m": "Elev_m",
        "tier": "Tier",
        "tmin_c": "Min_C",
        "tmax_c": "Max_C",
        "tavg_c": "Avg_C",
        "rain_24h_mm": "Rain_24h_mm",
        "rh_avg_pct": "RH_pct",
        "wind_kmh": "Wind_kmh",
        "wind_dir": "Wind_Dir",
        "obs_hour_utc": "Obs_Hour_UTC",
    }
    keep = [c for c in col_map if c in merged_df.columns]
    counts: dict[str, int] = {}
    for st_name, grp in merged_df.groupby("state"):
        out_df = grp[keep].rename(columns=col_map).sort_values(["Date", "Station"], ascending=[False, True])
        slug = state_slug(str(st_name))
        out_df.to_csv(ARCHIVE_BY_STATE_DIR / f"{slug}.csv", index=False)
        counts[str(st_name)] = int(len(out_df))
    return counts

NW_STATES = {
    "Jammu & Kashmir": "J&K",
    "Ladakh": "LA",
    "Himachal Pradesh": "HP",
    "Uttarakhand": "UK",
    "Punjab": "PB",
    "Haryana": "HR",
    "Chandigarh": "CH",
    "NCT of Delhi": "DL",
    "Rajasthan": "RJ",
    "Uttar Pradesh": "UP",
}

_STATE_POLYS_CACHE: list[tuple[str, list[list[tuple[float, float]]]]] | None = None


def _load_nw_state_polys() -> list[tuple[str, list[list[tuple[float, float]]]]]:
    global _STATE_POLYS_CACHE
    if _STATE_POLYS_CACHE is not None:
        return _STATE_POLYS_CACHE
    gj_path = DATA_DIR / "static" / "india_states.geojson"
    out: list[tuple[str, list[list[tuple[float, float]]]]] = []
    if gj_path.exists():
        gj = json.loads(gj_path.read_text(encoding="utf-8"))
        for feat in gj.get("features", []):
            props = feat.get("properties") or {}
            nm = props.get("ST_NM") or props.get("st_nm") or ""
            if nm not in NW_STATES:
                continue
            geom = feat.get("geometry") or {}
            gtype = geom.get("type")
            coords = geom.get("coordinates") or []
            polys = [coords] if gtype == "Polygon" else (coords if gtype == "MultiPolygon" else [])
            for poly in polys:
                if not poly:
                    continue
                outer = [(float(pt[0]), float(pt[1])) for pt in poly[0]]
                out.append((nm, [outer]))
    _STATE_POLYS_CACHE = out
    return out


def _point_in_ring(lon: float, lat: float, ring: list[tuple[float, float]]) -> bool:
    inside = False
    n = len(ring)
    j = n - 1
    for i in range(n):
        xi, yi = ring[i]
        xj, yj = ring[j]
        if ((yi > lat) != (yj > lat)) and (lon < (xj - xi) * (lat - yi) / ((yj - yi) or 1e-12) + xi):
            inside = not inside
        j = i
    return inside


STATION_STATE_OVERRIDES = {
    "42104": "Himachal Pradesh",  # Nahan sits on HP/HR border vertex
}


def _locate_nw_state(lat: float, lon: float, wmo_id: str | None = None) -> str | None:
    if wmo_id and wmo_id in STATION_STATE_OVERRIDES:
        return STATION_STATE_OVERRIDES[wmo_id]
    for nm, poly in _load_nw_state_polys():
        if _point_in_ring(lon, lat, poly[0]):
            return nm
    return None


def _clean_num(raw: str) -> float | None:
    s = re.sub(r"<[^>]+>", "", raw).strip()
    if not s or s in {"-", "--", "----", "Tr", "T", "NA", "N/A"}:
        return 0.0 if s in {"Tr", "T"} else None
    m = re.search(r"-?\d+(?:\.\d+)?", s)
    if not m:
        return None
    try:
        return float(m.group(0))
    except ValueError:
        return None


def _clean_station_name(name: str) -> str:
    n = re.sub(r"\s+", " ", name).strip()
    n = n.replace("New Delhi / Safdarjung", "Delhi (Safdarjung)")
    n = n.replace("New Delhi / Palam", "Delhi (Palam)")
    n = n.replace("Qazi Gund", "Qazigund")
    n = n.replace("Dharmsala", "Dharamshala")
    n = n.replace("Mukteshwar Kumaon", "Mukteshwar")
    return n


def _elev_tier(elev_m: int) -> str:
    if elev_m >= 1500:
        return "high_himalaya"
    if elev_m >= 600:
        return "hills"
    return "plains"


def _format_tweet(header: str, rows: list[dict[str, Any]], value_key: str, unit: str, footer: str) -> str:
    """Assemble a clean <=280-char tweet fitting as many top ranked districts as possible."""
    lines = [header, ""]
    rank = 1
    for r in rows:
        val = r.get(value_key)
        if val is None:
            continue
        short_st = NW_STATES.get(r["state"], r["state"][:2].upper())
        raw_nm = r["station_name"].split("/")[0].strip()
        # Preserve specific Delhi observatories (Safdarjung/Palam/Ridge/Ayanagar)
        if raw_nm.startswith("Delhi ("):
            name = raw_nm.replace("(", "").replace(")", "")
        else:
            name = re.sub(r"\s*\([^)]*\)", "", raw_nm).strip()
        if len(name) > 16:
            name = name[:15].rstrip() + "."
        cand = f"{rank}. {name} ({short_st}): {val:.1f}{unit}"
        projected = "\n".join(lines + [cand, "", footer])
        if len(projected) > 278:
            break
        lines.append(cand)
        rank += 1
    lines.extend(["", footer])
    return "\n".join(lines)


def _short_st_name(r: dict[str, Any]) -> str:
    raw_nm = r["station_name"].split("/")[0].strip()
    if raw_nm.startswith("Delhi ("):
        name = raw_nm.replace("(", "").replace(")", "")
    else:
        name = re.sub(r"\s*\([^)]*\)", "", raw_nm).strip()
    if len(name) > 13:
        name = name[:12].rstrip() + "."
    return name


def _format_combined_tweet(
    title: str,
    low_rows: list[dict[str, Any]],
    high_rows: list[dict[str, Any]],
    footer: str,
) -> str:
    """Pack BOTH Lowest Min and Highest Max into one crisp <=280-char tweet."""
    # Try (4 low, 4 high) -> (4 low, 3 high) -> (3 low, 3 high) -> (3 low, 2 high)
    for n_lo, n_hi in [(4, 4), (4, 3), (3, 3), (3, 2), (2, 2)]:
        parts = [title, ""]
        if low_rows:
            parts.append("🥶 Lowest Min")
            for idx, r in enumerate(low_rows[:n_lo], 1):
                st = NW_STATES.get(r["state"], r["state"][:2].upper())
                parts.append(f"{idx}. {_short_st_name(r)} ({st}): {r['tmin_c']:.1f}°C")
        if high_rows:
            parts.extend(["", "🔥 Highest Max"])
            for idx, r in enumerate(high_rows[:n_hi], 1):
                st = NW_STATES.get(r["state"], r["state"][:2].upper())
                parts.append(f"{idx}. {_short_st_name(r)} ({st}): {r['tmax_c']:.1f}°C")
        parts.extend(["", footer])
        text = "\n".join(parts)
        if len(text) <= 280:
            return text
    return "\n".join([title, "", footer])


def build_daily_tweets(obs_date_label: str, records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Generate <=280-char automated tweets:
    1) NW India Plains (Max & Min combined in one tweet)
    2) NW Himalayas (Max & Min combined in one tweet)
    3) Bonus Rain tweet (only when >=1 station records >=0.5 mm)
    """
    footer = "🤖 Automated · IMD/WMO · #NWIndia"
    plains = [r for r in records if r["tier"] == "plains"]
    hills = [r for r in records if r["tier"] in ("hills", "high_himalaya")]

    p_min = sorted([r for r in plains if r["tmin_c"] is not None], key=lambda x: x["tmin_c"])
    p_max = sorted([r for r in plains if r["tmax_c"] is not None], key=lambda x: -x["tmax_c"])
    h_min = sorted([r for r in hills if r["tmin_c"] is not None], key=lambda x: x["tmin_c"])
    h_max = sorted([r for r in hills if r["tmax_c"] is not None], key=lambda x: -x["tmax_c"])
    wet = sorted([r for r in records if (r["rain_24h_mm"] or 0.0) >= 0.5], key=lambda x: -(x["rain_24h_mm"] or 0.0))

    tweets: dict[str, dict[str, Any]] = {}
    if p_min or p_max:
        hdr = f"🌡️ NW India Plains — {obs_date_label}"
        txt = _format_combined_tweet(hdr, p_min, p_max, footer)
        tweets["plains"] = {"label": "plains", "title": hdr, "text": txt, "chars": len(txt)}
    if h_min or h_max:
        hdr = f"🏔️ NW Himalayas — {obs_date_label}"
        txt = _format_combined_tweet(hdr, h_min, h_max, footer)
        tweets["himalayas"] = {"label": "himalayas", "title": hdr, "text": txt, "chars": len(txt)}
    if wet:
        hdr = f"🌧️ Top 24h Rain — NW India ({obs_date_label})"
        txt = _format_tweet(hdr, wet[:8], "rain_24h_mm", " mm", footer)
        tweets["rain_24h"] = {"label": "rain_24h", "title": hdr, "text": txt, "chars": len(txt)}

    # Dedicated Delhi IMD observatories tweet (sorted coldest min first)
    delhi_rows = sorted(
        [r for r in records if r["state"] == "NCT of Delhi" and (r["tmin_c"] is not None or r["tmax_c"] is not None)],
        key=lambda x: x["tmin_c"] if x["tmin_c"] is not None else 99.0,
    )
    if delhi_rows:
        d_hdr = f"🏛️ Delhi Weather — {obs_date_label}\n(Min / Max · IMD)"
        d_footer = "🤖 Automated · IMD/WMO · #DelhiWeather"
        d_lines = [d_hdr, ""]
        for r in delhi_rows:
            nm = r["station_name"]
            nm = nm.replace("New Delhi / ", "").replace("New Delhi (", "").replace("Delhi (", "").replace(")", "").strip()
            t_lo = f"{r['tmin_c']:.1f}°" if r["tmin_c"] is not None else "—"
            t_hi = f"{r['tmax_c']:.1f}°C" if r["tmax_c"] is not None else "—"
            rain = f" · {r['rain_24h_mm']:.1f}mm" if (r["rain_24h_mm"] or 0.0) >= 0.1 else ""
            cand = f"• {nm}: {t_lo} / {t_hi}{rain}"
            if len("\n".join(d_lines + [cand, "", d_footer])) > 278:
                break
            d_lines.append(cand)
        d_lines.extend(["", d_footer])
        d_txt = "\n".join(d_lines)
        tweets["delhi"] = {"label": "delhi", "title": f"🏛️ Delhi Weather — {obs_date_label}", "text": d_txt, "chars": len(d_txt)}
    return tweets


def _parse_ogimet_html(html: str, obs_date_str: str, obs_hour_utc: int) -> list[dict[str, Any]]:
    """Parse exact Ogimet gsynres HTML rows into validated NW India IMD observatory dicts."""
    anchor = html.find("ind=42182")
    if anchor < 0:
        anchor = html.find("ind=42027")
    if anchor < 0:
        return []
    t_start = html.rfind("<TABLE", 0, anchor)
    if t_start < 0:
        t_start = html.rfind("<table", 0, anchor)
    t_end = html.find("</TABLE>", anchor)
    if t_end < 0:
        t_end = html.find("</table>", anchor)
    table_html = html[t_start : (t_end if t_end > 0 else len(html))]

    row_chunks = re.split(r"<TR\b[^>]*>", table_html, flags=re.I)
    meta_pat = re.compile(
        r"ind=(4[23]\d{3}).*?Lat=(\d+)-(\d+)(?:-(\d+))?N\s+Lon=(\d+)-(\d+)(?:-(\d+))?E\s+Alt=(\d+)\s*m.*?CAPTION,\s*'[^']*-\s*([^']+)\s*\(India\)",
        re.I | re.S,
    )
    records: list[dict[str, Any]] = []
    seen_wmo: set[str] = set()

    for chunk in row_chunks:
        if "(India)" not in chunk or "ind=4" not in chunk:
            continue
        mm = meta_pat.search(chunk)
        if not mm:
            continue
        wmo, la_d, la_m, la_s, lo_d, lo_m, lo_s, alt_s, raw_name = mm.groups()
        if wmo in seen_wmo:
            continue
        lat = int(la_d) + int(la_m) / 60.0 + int(la_s or 0) / 3600.0
        lon = int(lo_d) + int(lo_m) / 60.0 + int(lo_s or 0) / 3600.0
        if not (23.4 <= lat <= 37.6 and 68.0 <= lon <= 84.8):
            continue
        state = _locate_nw_state(lat, lon, wmo_id=wmo)
        if not state:
            continue

        tds = re.findall(r"<TD\b[^>]*>(.*?)</TD>", chunk, re.I | re.S)
        if len(tds) < 6:
            continue
        tmax = _clean_num(tds[1]) if len(tds) > 1 else None
        tmin = _clean_num(tds[2]) if len(tds) > 2 else None
        tavg = _clean_num(tds[3]) if len(tds) > 3 else None
        td_avg = _clean_num(tds[4]) if len(tds) > 4 else None
        rh_avg = _clean_num(tds[5]) if len(tds) > 5 else None
        wind_dir_raw = re.sub(r"<[^>]+>", "", tds[7]).strip() if len(tds) > 7 else None
        wind_kmh = _clean_num(tds[8]) if len(tds) > 8 else None
        pres_hpa = _clean_num(tds[9]) if len(tds) > 9 else None
        rain_24h = _clean_num(tds[10]) if len(tds) > 10 else None
        vis_km = _clean_num(tds[14]) if len(tds) > 14 else None

        if tmax is not None and not (-30.0 <= tmax <= 55.0):
            tmax = None
        if tmin is not None and not (-40.0 <= tmin <= 45.0):
            tmin = None
        if tmin is not None and tmax is not None and tmin > tmax + 0.2:
            tmin, tmax = None, None
        if tmin is None and tmax is None:
            continue
        if rain_24h is not None and (rain_24h < 0 or rain_24h > 500):
            rain_24h = None

        elev_m = int(alt_s)
        seen_wmo.add(wmo)
        records.append(
            {
                "obs_date": obs_date_str,
                "obs_hour_utc": obs_hour_utc,
                "wmo_id": wmo,
                "station_name": _clean_station_name(raw_name),
                "state": state,
                "state_code": NW_STATES[state],
                "lat": round(lat, 3),
                "lon": round(lon, 3),
                "elev_m": elev_m,
                "tier": _elev_tier(elev_m),
                "tmin_c": round(tmin, 1) if tmin is not None else None,
                "tmax_c": round(tmax, 1) if tmax is not None else None,
                "tavg_c": round(tavg, 1) if tavg is not None else None,
                "td_avg_c": round(td_avg, 1) if td_avg is not None else None,
                "rh_avg_pct": round(rh_avg, 0) if rh_avg is not None else None,
                "wind_dir": wind_dir_raw if wind_dir_raw and wind_dir_raw != "-" else None,
                "wind_kmh": round(wind_kmh, 1) if wind_kmh is not None else None,
                "mslp_hpa": round(pres_hpa, 1) if pres_hpa is not None else None,
                "rain_24h_mm": round(rain_24h, 1) if rain_24h is not None else 0.0,
                "vis_km": round(vis_km, 1) if vis_km is not None else None,
            }
        )
    return records


def fetch_imd_daily_extremes(target_utc: datetime | None = None) -> dict[str, Any]:
    """Fetch official daily recorded IMD/WMO Min/Max across ALL available NW India districts."""
    ensure_dirs()
    TWEETS_DIR.mkdir(parents=True, exist_ok=True)
    now_utc = target_utc or datetime.now(timezone.utc)

    candidates: list[tuple[datetime, int]] = []
    if now_utc.hour >= 13:
        candidates.append((now_utc, 12))
    candidates.append((now_utc, 6))
    candidates.append((now_utc - timedelta(days=1), 12))
    candidates.append((now_utc - timedelta(days=1), 6))

    records: list[dict[str, Any]] = []
    chosen_date = now_utc
    chosen_hour = 6
    with httpx.Client(
        timeout=35.0,
        follow_redirects=True,
        verify=False,
        headers={"User-Agent": "Mozilla/5.0 (compatible; NWIndiaWeather/1.0)"},
    ) as client:
        for dt, hr in candidates:
            params = {
                "lang": "en",
                "state": "Ind",
                "rank": "600",
                "ano": dt.strftime("%Y"),
                "mes": dt.strftime("%m"),
                "day": dt.strftime("%d"),
                "hora": f"{hr:02d}",
                "ord": "REV",
                "Send": "Send",
            }
            try:
                r = client.get(OGIMET_URL, params=params)
                if r.status_code != 200 or len(r.text) < 20000:
                    continue
                parsed = _parse_ogimet_html(r.text, dt.strftime("%Y-%m-%d"), hr)
                if len(parsed) >= 20:
                    records = parsed
                    chosen_date = dt
                    chosen_hour = hr
                    logger.info("IMD/WMO daily extremes (%s %02d UTC): %d NW India districts", dt.strftime("%Y-%m-%d"), hr, len(parsed))
                    break
            except Exception as exc:
                logger.warning("Ogimet extremes fetch failed (%s %02d UTC): %s", dt.strftime("%Y-%m-%d"), hr, exc)

    if not records:
        if EXTREMES_JSON_PATH.exists():
            logger.warning("No fresh extremes fetched; returning cached snapshot.")
            return json.loads(EXTREMES_JSON_PATH.read_text(encoding="utf-8"))
        return {"obs_date": now_utc.strftime("%Y-%m-%d"), "station_count": 0, "records": [], "tweets": {}}

    obs_date_str = chosen_date.strftime("%Y-%m-%d")
    obs_date_label = chosen_date.strftime("%d %b %Y")
    tweets = build_daily_tweets(obs_date_label, records)

    min_ranked = sorted([r for r in records if r["tmin_c"] is not None], key=lambda x: x["tmin_c"])
    max_ranked = sorted([r for r in records if r["tmax_c"] is not None], key=lambda x: -x["tmax_c"])
    plains_min = [r for r in min_ranked if r["tier"] == "plains"]
    hills_min = [r for r in min_ranked if r["tier"] in ("hills", "high_himalaya")]
    cold_day = sorted([r for r in records if r["tier"] == "plains" and r["tmax_c"] is not None], key=lambda x: x["tmax_c"])

    state_counts: dict[str, int] = {}
    for r in records:
        state_counts[r["state"]] = state_counts.get(r["state"], 0) + 1

    payload = {
        "obs_date": obs_date_str,
        "obs_date_label": obs_date_label,
        "obs_window_utc": f"{obs_date_str} {chosen_hour:02d}:00 UTC",
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": "Official IMD/WMO GTS Daily Synoptic Reports",
        "station_count": len(records),
        "state_counts": dict(sorted(state_counts.items(), key=lambda kv: -kv[1])),
        "highlights": {
            "coldest_plain": plains_min[0] if plains_min else None,
            "coldest_hill": hills_min[0] if hills_min else None,
            "warmest_all": max_ranked[0] if max_ranked else None,
            "coldest_day_plain": cold_day[0] if cold_day else None,
        },
        "top_min": min_ranked[:25],
        "top_max": max_ranked[:25],
        "records": sorted(records, key=lambda x: (x["state"], x["station_name"])),
        "tweets": tweets,
    }

    EXTREMES_JSON_PATH.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    for k, tw in tweets.items():
        (TWEETS_DIR / f"{obs_date_str}_{k}.txt").write_text(tw["text"], encoding="utf-8")
        (DATA_DIR / "imd" / f"daily_tweet_{k}.txt").write_text(tw["text"], encoding="utf-8")

    new_df = pd.DataFrame(records)
    if EXTREMES_HIST_PATH.exists():
        old_df = pd.read_parquet(EXTREMES_HIST_PATH)
        merged = (
            pd.concat([old_df, new_df], ignore_index=True)
            .drop_duplicates(subset=["obs_date", "wmo_id"], keep="last")
            .sort_values(["obs_date", "state", "station_name"])
            .reset_index(drop=True)
        )
    else:
        merged = new_df
    merged.to_parquet(EXTREMES_HIST_PATH, index=False)
    write_state_csv_archives(merged)
    logger.info("Saved %d daily records, per-state CSV archives & %d tweets (archive=%d rows)", len(records), len(tweets), len(merged))
    return payload


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    res = fetch_imd_daily_extremes()
    print(f"\n=== {res['obs_date_label']} ({res['obs_window_utc']}) — {res['station_count']} NW India IMD Observatories ===")
    print("By state:", res.get("state_counts"))
    print("\n--- GENERATED TWEETS ---")
    for k, tw in res.get("tweets", {}).items():
        print(f"\n[{k}] ({tw['chars']}/280 chars)\n{tw['text']}")
