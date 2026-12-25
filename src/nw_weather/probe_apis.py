"""Fast live probe for IMD public pages, METAR stations, and Open-Meteo models."""

from __future__ import annotations

import re
import httpx


def main() -> None:
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) NW-Weather-Research/0.1"}
    with httpx.Client(timeout=15.0, headers=headers, follow_redirects=True) as client:
        print("=== 1. Probing IMD Public City Weather Page (New Delhi 42182) ===")
        for u in [
            "https://city.imd.gov.in/citywx/city_weather.php?id=42182",
            "https://city.imd.gov.in/citywx/city_weather_test_try_2.php?id=42182",
        ]:
            try:
                r = client.get(u)
                text = r.text
                m_max = re.search(r"Today'?s?\s*Max\.?\s*Temp[^0-9\-]*([\-0-9.]+)", text, re.I)
                m_min = re.search(r"Today'?s?\s*Min\.?\s*Temp[^0-9\-]*([\-0-9.]+)", text, re.I)
                print(f"  {u}: HTTP {r.status_code}, len={len(text)}, has_max={m_max.group(1) if m_max else None}, has_min={m_min.group(1) if m_min else None}")
                if r.status_code == 200 and len(text) > 500:
                    # Print snippet of temperature lines
                    clean = re.sub(r"<[^>]+>", " ", text)
                    clean = re.sub(r"\s+", " ", clean)
                    idx = clean.lower().find("max")
                    if idx >= 0:
                        print("   snippet:", clean[max(0, idx - 80) : idx + 320])
            except Exception as exc:
                print(f"  {u}: ERROR {exc}")

        print("\n=== 2. Probing Real-Time Indian Airport METAR (IMD/AAI Synoptic Stations) ===")
        try:
            r = client.get(
                "https://aviationweather.gov/api/data/metar",
                params={"ids": "VIDP,VIJP,VICG,VIAR,VIJO,VIDN,VISR,VIJU,VILH,VAUD,VIAG", "format": "json"},
            )
            print(f"  METAR API: HTTP {r.status_code}")
            if r.status_code == 200:
                for rec in r.json()[:8]:
                    print(f"    {rec.get('icaoId')} ({rec.get('name')}): temp={rec.get('temp')}°C, dewp={rec.get('dewp')}°C, wspd={rec.get('wspd')}kt, obs={rec.get('reportTime')}")
        except Exception as exc:
            print("  METAR error:", exc)

        print("\n=== 3. Probing Open-Meteo Live Models (Delhi) ===")
        for mid in ["ecmwf_ifs025", "ecmwf_aifs025", "ecmwf_aifs025_single", "gfs_global", "icon_global", "gem_global"]:
            r = client.get(
                "https://api.open-meteo.com/v1/forecast",
                params={"latitude": 28.5844, "longitude": 77.2031, "hourly": "temperature_2m,precipitation", "models": mid, "forecast_days": 2},
            )
            if r.status_code == 200:
                j = r.json()
                vals = [x for x in j.get("hourly", {}).get("temperature_2m", []) if x is not None]
                print(f"  {mid:22s}: OK (n={len(vals)}, elev={j.get('elevation')})")
            else:
                print(f"  {mid:22s}: HTTP {r.status_code}")

        print("\n=== 4. Probing Open-Meteo Previous Runs Archive (2025-01-10 & 2024-06-15 Delhi) ===")
        for dt in ["2024-06-15", "2025-01-10", "2026-01-10"]:
            print(f"  Date {dt}:")
            for mid in ["ecmwf_ifs025", "gfs_global", "icon_global", "gem_global"]:
                r = client.get(
                    "https://previous-runs-api.open-meteo.com/v1/forecast",
                    params={
                        "latitude": 28.5844,
                        "longitude": 77.2031,
                        "start_date": dt,
                        "end_date": dt,
                        "hourly": "temperature_2m,temperature_2m_previous_day3,temperature_2m_previous_day6",
                        "models": mid,
                    },
                )
                if r.status_code == 200:
                    h = r.json().get("hourly", {})
                    d0 = sum(x is not None for x in h.get("temperature_2m", []))
                    d3 = sum(x is not None for x in h.get("temperature_2m_previous_day3", []))
                    d6 = sum(x is not None for x in h.get("temperature_2m_previous_day6", []))
                    print(f"    {mid:15s}: d0={d0:2d}, d3={d3:2d}, d6={d6:2d}")
                else:
                    print(f"    {mid:15s}: HTTP {r.status_code}")


if __name__ == "__main__":
    main()
