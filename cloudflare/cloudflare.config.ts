// Cloudflare CLI (`cf`) configuration for https://forecast.nw-mausam.workers.dev
// Serves pre-computed 7-day Phase 1C forecasts via Workers Static Assets + live edge IMD polling.
export default {
  name: "forecast",
  main: "./worker.js",
  compatibility_date: "2026-12-25",
  observability: {
    enabled: true,
    traces: {
      enabled: true,
    },
  },
  assets: {
    directory: "./public",
    binding: "ASSETS",
    run_worker_first: ["/api/*"],
  },
};
