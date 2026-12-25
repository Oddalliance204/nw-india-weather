import { bindings, defineConfig } from "cf/config";

export default defineConfig({
  worker: {
    name: "forecast",
    entrypoint: "./worker.js",
    compatibilityDate: "2026-12-25",
    workersDev: true,
    observability: {
      enabled: true,
      traces: {
        enabled: true,
      },
    },
    bindings: {
      ASSETS: bindings.assets(),
    },
    assets: {
      runWorkerFirst: ["/api/*"],
    },
  },
});
