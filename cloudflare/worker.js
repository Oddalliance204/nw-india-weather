/**
 * Cloudflare Worker for www.nwindweather.in
 *
 * Serves pre-computed Phase 1C 7-day 3-hourly NW India forecasts via Workers Static Assets
 * (env.ASSETS) and refreshes live IMD / IMD-AAI synoptic temperatures directly at the edge.
 */

const METAR_ICAO_MAP = {
  VIDD: "IN_DEL_SAF",
  VICG: "IN_CHD",
  VIAR: "IN_ASR",
  VILD: "IN_LDH",
  VIAM: "IN_AMB",
  VIHR: "IN_HSR",
  VIAG: "IN_AGR",
  VIBY: "IN_BEK",
  VIJP: "IN_JAI",
  VIJO: "IN_JDH",
  VIJR: "IN_JSA",
  VIBK: "IN_BKN",
  VIKO: "IN_KOT",
  VAUD: "IN_UDR",
  VIDN: "IN_DDN",
  VIJU: "IN_IXJ",
  VISM: "IN_SLV",
  VIGG: "IN_DHM",
  VISR: "IN_SXR",
  VILH: "IN_IXL",
  VIBR: "IN_KUU",
};

function rhFromTTd(t, td) {
  if (t == null || td == null || Number.isNaN(t) || Number.isNaN(td)) return null;
  const es = 6.112 * Math.exp((17.67 * t) / (t + 243.5));
  const e = 6.112 * Math.exp((17.67 * td) / (td + 243.5));
  return Math.max(0, Math.min(100, Math.round((100 * e) / es)));
}

async function fetchLiveImdEdge(forceRefresh = false) {
  // Never use caches.default (which got pinned to a 71h-old Dec 26 snapshot on Indian edge PoPs!).
  // Always pull fresh live METAR directly with a 1-minute cache-buster (~120ms edge latency).
  const liveByStation = {};
  const nowIso = new Date().toISOString();
  const minuteBucket = forceRefresh ? Date.now() : Math.floor(Date.now() / 60000);

  // 1. Live Indian Airport Synoptic METAR (IMD / AAI observatories)
  try {
    const ids = Object.keys(METAR_ICAO_MAP).join(",");
    const r = await fetch(
      `https://aviationweather.gov/api/data/metar?ids=${ids}&format=json&_=${minuteBucket}`,
      {
        headers: {
          "User-Agent": "nwindweather.in/1.0 (NW India Weather AI)",
          "Cache-Control": "no-cache",
        },
        cf: { cacheTtl: 0, cacheEverything: false },
      },
    );
    if (r.ok) {
      const recs = await r.json();
      for (const rec of recs) {
        const sid = METAR_ICAO_MAP[String(rec.icaoId || "").toUpperCase()];
        if (!sid) continue;
        const temp = typeof rec.temp === "number" ? rec.temp : null;
        const dewp = typeof rec.dewp === "number" ? rec.dewp : null;
        const wspd = typeof rec.wspd === "number" ? Math.round(rec.wspd * 1.852 * 10) / 10 : null;
        liveByStation[sid] = {
          imd_current_temp_c: temp,
          imd_current_rh_pct: rhFromTTd(temp, dewp),
          imd_current_wind_kmh: wspd,
          imd_obs_time: rec.reportTime || nowIso,
          imd_source: "IMD/AAI Synoptic METAR",
        };
      }
    }
  } catch (err) {
    console.log(JSON.stringify({ level: "warn", event: "metar_fetch_failed", error: String(err) }));
  }

  // 2. Official IMD Mausam Portal fallback ONLY if VIDD Safdarjung METAR was unavailable
  if (!liveByStation["IN_DEL_SAF"]) {
    try {
      const r2 = await fetch(`https://mausam.imd.gov.in/?_=${minuteBucket}`, {
        headers: { "User-Agent": "Mozilla/5.0 (compatible; nwindweather.in/1.0)" },
        cf: { cacheTtl: 0, cacheEverything: false },
      });
      if (r2.ok) {
        const html = await r2.text();
        const idx = html.indexOf("New Delhi-Safdarjung");
        if (idx >= 0) {
          const chunk = html.slice(idx, idx + 700).replace(/<[^>]+>/g, " ").replace(/\s+/g, " ");
          const mt = chunk.match(/(-?\d+(?:\.\d+)?)\s*o\s*C/i);
          const mrh = chunk.match(/(\d+)\s*%/);
          const mw = chunk.match(/(\d+(?:\.\d+)?)\s*Km\/h/i);
          if (mt) {
            liveByStation["IN_DEL_SAF"] = {
              imd_current_temp_c: parseFloat(mt[1]),
              imd_current_rh_pct: mrh ? parseFloat(mrh[1]) : null,
              imd_current_wind_kmh: mw ? parseFloat(mw[1]) : null,
              imd_obs_time: nowIso,
              imd_source: "IMD Mausam Portal",
            };
          }
        }
      }
    } catch (err) {
      console.log(JSON.stringify({ level: "warn", event: "imd_portal_fetch_failed", error: String(err) }));
    }
  }

  return { updated_at_utc: nowIso, stations: liveByStation };
}

async function readAssetJson(env, assetPath) {
  const resp = await env.ASSETS.fetch(new Request(`https://assets.local${assetPath}`));
  if (!resp.ok) return null;
  return resp.json();
}

function jsonResponse(data, maxAge = 0) {
  const cc = maxAge <= 0 ? "no-store, no-cache, must-revalidate" : `public, max-age=${maxAge}`;
  return new Response(JSON.stringify(data), {
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      "Cache-Control": cc,
      "CDN-Cache-Control": cc,
      "Access-Control-Allow-Origin": "*",
    },
  });
}

export default {
  async fetch(request, env, ctx) {
    const url = new URL(request.url);
    const path = url.pathname;

    // Canonical redirect: nwindweather.in -> www.nwindweather.in
    if (url.hostname === "nwindweather.in") {
      url.hostname = "www.nwindweather.in";
      return Response.redirect(url.toString(), 301);
    }

    try {
      // Static pass-through routes mapped to bundled snapshot assets
      if (path === "/api/map-frames") {
        const asset = await env.ASSETS.fetch(new Request("https://assets.local/api/map-frames.json"));
        return new Response(asset.body, {
          status: asset.status,
          headers: { "Content-Type": "application/json; charset=utf-8", "Cache-Control": "public, max-age=600" },
        });
      }

      if (path === "/api/verification" || path === "/api/verification.json") {
        const asset = await env.ASSETS.fetch(new Request("https://assets.local/api/verification.json"));
        return new Response(asset.body, {
          status: asset.status,
          headers: { "Content-Type": "application/json; charset=utf-8", "Cache-Control": "public, max-age=1800" },
        });
      }

      if (path === "/api/live-ledger" || path === "/api/live-ledger.json") {
        const asset = await env.ASSETS.fetch(new Request("https://assets.local/api/live-ledger.json"));
        return new Response(asset.body, {
          status: asset.status,
          headers: { "Content-Type": "application/json; charset=utf-8", "Cache-Control": "public, max-age=300" },
        });
      }

      if (path === "/api/station-calibration" || path === "/api/station-calibration.json") {
        const asset = await env.ASSETS.fetch(new Request("https://assets.local/api/station-calibration.json"));
        return new Response(asset.body, {
          status: asset.status,
          headers: { "Content-Type": "application/json; charset=utf-8", "Cache-Control": "public, max-age=1800" },
        });
      }

      if (path === "/api/geo/india-states") {
        const asset = await env.ASSETS.fetch(new Request("https://assets.local/api/geo/india-states.geojson"));
        return new Response(asset.body, {
          status: asset.status,
          headers: { "Content-Type": "application/geo+json; charset=utf-8", "Cache-Control": "public, max-age=86400" },
        });
      }

      // Live IMD refresh endpoint (works directly on Cloudflare Edge!)
      if (path === "/api/refresh-imd" && request.method === "POST") {
        const live = await fetchLiveImdEdge(true);
        return jsonResponse({
          status: "ok",
          live_temp_count: Object.keys(live.stations || {}).length,
          updated_at_utc: live.updated_at_utc,
        }, 0);
      }

      // Refresh-all falls back cleanly to live IMD edge refresh on static edge deployment
      if (path === "/api/refresh-all" && request.method === "POST") {
        const live = await fetchLiveImdEdge(true);
        return jsonResponse({
          status: "ok",
          mode: "cloudflare-edge",
          imd_live_count: Object.keys(live.stations || {}).length,
          note: "Live IMD observations refreshed at edge; 7-day NWP forecasts update twice daily (00Z/12Z).",
        }, 0);
      }

      // Overview with live edge IMD temperatures overlaid (handles both /api/overview and /api/overview.json)
      if (path === "/api/overview" || path === "/api/overview.json") {
        const [ov, live] = await Promise.all([readAssetJson(env, "/api/overview.json"), fetchLiveImdEdge(false)]);
        if (!ov) return jsonResponse({ error: "Overview snapshot missing" }, 0);
        const liveMap = live?.stations || {};
        for (const st of ov.stations || []) {
          const patch = liveMap[st.station_id];
          if (patch && patch.imd_current_temp_c != null) {
            Object.assign(st, patch);
          }
        }
        return jsonResponse(ov, 0);
      }

      // IMD Major Cities Board with live edge readings + live MAE recomputed
      if (path === "/api/imd/major-cities" || path === "/api/imd/major-cities.json") {
        const [board, live] = await Promise.all([
          readAssetJson(env, "/api/imd/major-cities.json"),
          fetchLiveImdEdge(false),
        ]);
        if (!board) return jsonResponse({ error: "IMD snapshot missing" }, 0);
        const liveMap = live?.stations || {};
        if (Object.keys(liveMap).length > 0) {
          board.updated_at_utc = live.updated_at_utc;
          for (const c of board.cities || []) {
            const patch = liveMap[c.station_id];
            if (patch && patch.imd_current_temp_c != null) {
              Object.assign(c, patch);
              if (c.pred_t2m_mean != null) {
                c.live_ml_err_c = Math.round((c.pred_t2m_mean - patch.imd_current_temp_c) * 100) / 100;
              }
            }
          }
        }
        return jsonResponse(board, 0);
      }

      // Single-station 7-day 3-hourly forecast with live IMD merged (handles both /api/forecast/ID and /api/forecast/ID.json)
      if (path.startsWith("/api/forecast/")) {
        const sid = path.slice("/api/forecast/".length).replace(/\.json$/i, "").replace(/[^A-Za-z0-9_]/g, "");
        const [data, live] = await Promise.all([
          readAssetJson(env, `/api/forecast/${sid}.json`),
          fetchLiveImdEdge(false),
        ]);
        if (!data) return new Response("Not Found", { status: 404 });
        const patch = live?.stations?.[sid];
        if (patch && patch.imd_current_temp_c != null) {
          data.imd = { ...(data.imd || {}), ...patch };
        }
        return jsonResponse(data, 0);
      }

      // Side-by-side 2-city compare
      if (path === "/api/compare") {
        const a = (url.searchParams.get("a") || "IN_DEL_SAF").replace(/[^A-Za-z0-9_]/g, "");
        const b = (url.searchParams.get("b") || "IN_SXR").replace(/[^A-Za-z0-9_]/g, "");
        const [sa, sb, live] = await Promise.all([
          readAssetJson(env, `/api/forecast/${a}.json`),
          readAssetJson(env, `/api/forecast/${b}.json`),
          fetchLiveImdEdge(false),
        ]);
        if (!sa || !sb) return new Response("Not Found", { status: 404 });
        if (live?.stations?.[a]) sa.imd = { ...(sa.imd || {}), ...live.stations[a] };
        if (live?.stations?.[b]) sb.imd = { ...(sb.imd || {}), ...live.stations[b] };
        return jsonResponse({ station_a: sa, station_b: sb }, 180);
      }

      // Serve static assets (index.html, CSV exports, robots.txt)
      return env.ASSETS.fetch(request);
    } catch (err) {
      console.log(JSON.stringify({ level: "error", path, error: String(err) }));
      return jsonResponse({ error: "Internal server error" }, 0);
    }
  },
};
