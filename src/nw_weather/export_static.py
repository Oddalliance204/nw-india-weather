"""Export a 100% self-contained drag-and-drop Cloudflare bundle + ZIP for www.nwindweather.in."""

from __future__ import annotations

import json
import os
import shutil
import zipfile
from pathlib import Path

from fastapi.testclient import TestClient

from nw_weather.api.app import app
from nw_weather.config import DATA_DIR, PROJECT_ROOT, load_stations

DIST_PUBLIC = PROJECT_ROOT / "cloudflare" / "public"
ZIP_OUT = PROJECT_ROOT / "nwindweather-cloudflare.zip"


def _adapt_html_for_static_hosting(html: str) -> str:
    """Rewrite API routes in index.html so it works seamlessly on both Cloudflare static assets & edge Worker."""
    html = html.replace("\r\n", "\n")
    site_url = os.getenv("SITE_URL", "https://forecast.nw-mausam.workers.dev").rstrip("/")
    site_brand = os.getenv("SITE_BRAND", "NW India Weather")
    html = html.replace(
        "<title>NW India Weather — 7-Day 3-Hourly Multi-Model Forecast & IMD Monitor</title>",
        f"<title>{site_brand} — NW India 7-Day 3-Hourly Multi-Model Forecast & Live IMD Monitor</title>\n"
        '  <meta name="description" content="High-accuracy 7-day 3-hourly multi-model AI weather forecasts (ECMWF IFS, AIFS, ICON, GFS, GEM) and live IMD temperatures for Northwest India." />\n'
        f'  <link rel="canonical" href="{site_url}/" />',
    )
    html = html.replace(
        '<span class="text-base sm:text-lg font-bold tracking-tight">NW India Weather</span>',
        f'<span class="text-base sm:text-lg font-bold tracking-tight">{site_brand}</span>',
    )

    # Map dynamic FastAPI endpoints to static JSON/GeoJSON snapshot paths
    replacements = [
        ("fetch('/api/overview')", "fetch('/api/overview.json?_=' + Date.now(), { cache: 'no-store' })"),
        ("fetch('/api/map-frames')", "fetch('/api/map-frames.json')"),
        ("fetch('/api/synoptic-wind-grid')", "fetch('/api/synoptic-wind-grid.json')"),
        ("fetch(`/api/forecast/${stationId}`)", "fetch(`/api/forecast/${stationId}.json?_=` + Date.now(), { cache: 'no-store' })"),
        ("fetch('/api/imd/major-cities')", "fetch('/api/imd/major-cities.json?_=' + Date.now(), { cache: 'no-store' })"),
        ("fetch('/api/imd/daily-extremes')", "fetch('/api/imd/daily-extremes.json?_=' + Date.now(), { cache: 'no-store' })"),
        ("fetch('/api/verification')", "fetch('/api/verification.json')"),
        ("fetch('/api/live-ledger')", "fetch('/api/live-ledger.json')"),
        ("fetch('/api/station-calibration')", "fetch('/api/station-calibration.json')"),
        ("fetch('/api/geo/india-states')", "fetch('/api/geo/india-states.geojson')"),
        # Keep POST /api/refresh-imd & /api/refresh-all hitting Cloudflare Edge worker.js live!
        (
            "const resp = await fetch(`/api/compare?a=${a}&b=${b}`);\n      const data = await resp.json();",
            "const [ra, rb] = await Promise.all([fetch(`/api/forecast/${a}.json`), fetch(`/api/forecast/${b}.json`)]);\n"
            "      const data = { station_a: await ra.json(), station_b: await rb.json() };",
        ),
    ]
    for old, new in replacements:
        assert old in html, f"Expected snippet not found while exporting static HTML: {old!r}"
        html = html.replace(old, new)

    return html


def export_static_bundle() -> tuple[Path, Path]:
    """Materialize all static HTML, JSON, CSV, and GeoJSON assets and build nwindweather-cloudflare.zip."""
    if DIST_PUBLIC.exists():
        shutil.rmtree(DIST_PUBLIC)
    (DIST_PUBLIC / "api" / "forecast").mkdir(parents=True, exist_ok=True)
    (DIST_PUBLIC / "api" / "export").mkdir(parents=True, exist_ok=True)
    (DIST_PUBLIC / "api" / "imd").mkdir(parents=True, exist_ok=True)
    (DIST_PUBLIC / "api" / "geo").mkdir(parents=True, exist_ok=True)

    client = TestClient(app)

    # 1. Self-contained static index.html branded for nwindweather.in
    html = _adapt_html_for_static_hosting(client.get("/").text)
    (DIST_PUBLIC / "index.html").write_text(html, encoding="utf-8")

    # 2. Core JSON payloads
    for route, rel_out in [
        ("/api/overview", "api/overview.json"),
        ("/api/map-frames", "api/map-frames.json"),
        ("/api/synoptic-wind-grid", "api/synoptic-wind-grid.json"),
        ("/api/verification", "api/verification.json"),
        ("/api/live-ledger", "api/live-ledger.json"),
        ("/api/station-calibration", "api/station-calibration.json"),
        ("/api/imd/major-cities", "api/imd/major-cities.json"),
        ("/api/imd/daily-extremes", "api/imd/daily-extremes.json"),
    ]:
        r = client.get(route)
        r.raise_for_status()
        (DIST_PUBLIC / rel_out).write_text(
            json.dumps(r.json(), separators=(",", ":")),
            encoding="utf-8",
        )

    # 3. All 25 stations forecast JSONs + downloadable CSVs
    for st in load_stations():
        rf = client.get(f"/api/forecast/{st.station_id}")
        rf.raise_for_status()
        (DIST_PUBLIC / "api" / "forecast" / f"{st.station_id}.json").write_text(
            json.dumps(rf.json(), separators=(",", ":")),
            encoding="utf-8",
        )
        rc = client.get(f"/api/export/{st.station_id}.csv")
        rc.raise_for_status()
        (DIST_PUBLIC / "api" / "export" / f"{st.station_id}.csv").write_text(rc.text, encoding="utf-8")

    # 4. Official Survey-of-India GeoJSON boundaries
    geo_src = DATA_DIR / "static" / "india_states.geojson"
    if geo_src.exists():
        shutil.copy2(geo_src, DIST_PUBLIC / "api" / "geo" / "india-states.geojson")

    # 5. Cloudflare _headers & robots.txt
    (DIST_PUBLIC / "_headers").write_text(
        "/api/*.json\n"
        "  Content-Type: application/json; charset=utf-8\n"
        "  Cache-Control: public, max-age=300\n\n"
        "/api/geo/*.geojson\n"
        "  Content-Type: application/geo+json; charset=utf-8\n"
        "  Cache-Control: public, max-age=86400\n\n"
        "/api/export/*.csv\n"
        "  Content-Type: text/csv; charset=utf-8\n"
        "  Cache-Control: public, max-age=600\n",
        encoding="utf-8",
    )
    (DIST_PUBLIC / "robots.txt").write_text(
        "User-agent: *\nAllow: /\n",
        encoding="utf-8",
    )

    # 6. Build root-level drag-and-drop ZIP for Cloudflare "Drop a folder, or a zip"
    if ZIP_OUT.exists():
        ZIP_OUT.unlink()
    with zipfile.ZipFile(ZIP_OUT, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for file_path in sorted(DIST_PUBLIC.rglob("*")):
            if file_path.is_file():
                zf.write(file_path, arcname=file_path.relative_to(DIST_PUBLIC).as_posix())

    total_files = sum(1 for _ in DIST_PUBLIC.rglob("*") if _.is_file())
    zip_kb = ZIP_OUT.stat().st_size / 1024.0
    print(f"Exported {total_files} static assets to {DIST_PUBLIC}")
    print(f"Built drag-and-drop Cloudflare ZIP: {ZIP_OUT} ({zip_kb:.1f} KB)")
    return DIST_PUBLIC, ZIP_OUT


if __name__ == "__main__":
    export_static_bundle()
