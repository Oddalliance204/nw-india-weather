# NW India 7-Day 3-Hourly Multi-Model Weather AI & Live IMD Dashboard

An open-source **Multi-Model Ensemble Post-Processing & Bias-Correction** system for Northwest India (`23.5°N–37.0°N`, `68.0°E–81.5°E`), combining diverse global NWP & AI weather models (**ECMWF IFS**, **ECMWF AIFS**, **NOAA GFS**, **DWD ICON**, **CMC GEM**) with **30-year ERA5-Land 3-hourly climatology** and **live IMD / Indian synoptic city observations**.

See [docs/ARCHITECTURE_AND_DATA_SPEC.md](docs/ARCHITECTURE_AND_DATA_SPEC.md) for the complete architecture, data schemas, anti-leakage rules, and Phase 2 spatial-grid roadmap.

## Quickstart

```powershell
# 1. Run full open-source ingestion (Live IMD, Live 5-Model WD Forecast, 30-yr Climatology, 2.5-yr Archives)
.\.venv\Scripts\python.exe -m nw_weather.run_ingest

# 2. Train horizon-bucketed LightGBM models & generate strict holdout verification scorecard
.\.venv\Scripts\python.exe -m nw_weather.models.train_all

# 3. Generate live 7-day 3-hourly forecasts & Western Disturbance diagnostics
.\.venv\Scripts\python.exe -m nw_weather.inference.predict_7d

# 4. Launch the interactive Web Dashboard & FastAPI backend
.\.venv\Scripts\uvicorn.exe nw_weather.api.app:app --host 127.0.0.1 --port 8000
```

Then open **http://127.0.0.1:8000** in your browser.
