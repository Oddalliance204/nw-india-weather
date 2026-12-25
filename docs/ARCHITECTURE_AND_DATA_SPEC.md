# NW India 7-Day Multi-Model Weather Forecasting System
## Architecture & Data Specification (Phase 1: Station Network → Phase 2: Spatial Grid)

> **Scope:** Northwest India (`23.5°N–37.0°N`, `68.0°E–81.5°E`)  
> **Resolution:** 3-hourly, 7-day horizon (**56 lead steps:** `+3h` to `+168h`)  
> **Targets:** 2m Temperature (`t2m`), 3-Hourly Precipitation (`pop_3h`, `precip_3h`), 10m Wind Speed (`ws10m`) — deterministic + calibrated uncertainty (`P10`, `P50`, `P90`)  
> **Inputs:** 100% Open-Source Multi-Model Forecasts + 30-Year Historical Climatology + Ground Truth Observations

---

## 1. System Architecture Overview

This system is a **Multi-Model Ensemble Post-Processing (Blending & Bias-Correction) Pipeline**. Rather than running an expensive atmospheric physics simulation from scratch, it combines operational forecasts from diverse global physics and AI weather models with 30-year local climatology, static terrain attributes, and recent observed model errors to learn location-, season-, and lead-time-specific corrections.

```mermaid
flowchart LR
    subgraph Inputs["Open-Source Data Inputs"]
        NWP["Multi-Model Forecasts<br/>(ECMWF IFS, AIFS, GFS, ICON, GEM)"]
        CLIM["30-Year Climatology<br/>(ERA5-Land 1995-2024)"]
        OBS["Ground Truth & Recent Obs<br/>(NOAA ISD/Meteostat, GPM IMERG, ERA5-Land)"]
        STATIC["Static Geography<br/>(Elevation, Orography Delta, Sub-Region)"]
    end

    subgraph Storage["Local Lakehouse (Parquet + DuckDB)"]
        RAW["Normalized Raw Tables<br/>(UTC Aligned, Trailing 3h Precip)"]
        FS["Feature Store<br/>(Strict No-Leakage Join)"]
    end

    subgraph Modeling["Phase 1 ML Engine (LightGBM / CatBoost)"]
        T2M["2m Temp Residual Models<br/>(Mean, P10, P50, P90)"]
        PRECIP["2-Stage Precip Hurdle Models<br/>(Calibrated PoP + Conditional Amount)"]
        WIND["10m Wind Speed Models<br/>(Mean, P10, P50, P90)"]
    end

    subgraph Serving["Verification & Serving"]
        POST["Post-Processing<br/>(Non-Crossing, Bounds, IST Mapping)"]
        EVAL["Lead-Day x Region x Season<br/>Verification Dashboard"]
        OUT["7-Day 3-Hourly Forecast<br/>(Parquet / JSON / API)"]
    end

    NWP --> RAW
    CLIM --> FS
    OBS --> RAW
    STATIC --> FS
    RAW --> FS

    FS --> T2M
    FS --> PRECIP
    FS --> WIND

    T2M --> POST
    PRECIP --> POST
    WIND --> POST
    POST --> OUT
    POST --> EVAL
    OBS --> EVAL
```

---

## 2. Spatial Design: NW India 25-Station Network

Northwest India spans extreme terrain and climate contrasts in a compact region. A single global weather model exhibits very different errors across the Thar Desert, the winter-fog-prone Indo-Gangetic Plains, and the steep Western Himalayas.

Phase 1 uses **25 stratified stations** across **4 climatic sub-regions**, chosen for (a) strong representation of NW India regimes and (b) reliable open-source METAR/SYNOP/ISD observation history:

| Sub-Region | Key Meteorological Regimes | Selected Stations (25 Total) | Approx. Elevation Range |
| :--- | :--- | :--- | :--- |
| **1. Indo-Gangetic Plains (IGP)** | Winter dense fog & cold pools, summer heatwaves, monsoon troughs | Delhi (Safdarjung / Palam), Chandigarh, Amritsar, Ludhiana, Patiala, Ambala, Hisar, Agra, Bareilly | 170 – 330 m |
| **2. Thar Desert & Semi-Arid Rajasthan** | Extreme diurnal swings, 45–50°C heatwaves, dust storms (*Andhi*), steep W–E monsoon gradient | Jaipur, Jodhpur, Jaisalmer, Bikaner, Barmer, Kota, Udaipur | 220 – 600 m |
| **3. Western Himalayan Foothills & Mid-Hills** | Steep elevation lapse-rate bias, intense orographic monsoon rain, cloudbursts | Dehradun, Jammu, Shimla, Dharamshala, Mukteshwar (Uttarakhand) | 300 – 2,270 m |
| **4. High Himalayas & Trans-Himalaya** | Winter Western Disturbances (WDs), heavy snow, cold desert extremes | Srinagar, Leh, Bhuntar (Kullu), Joshimath | 1,090 – 3,520 m |

> **Why this matters:** Training one pooled model across all 25 stations (with elevation, `elev_delta_m`, coordinates, and `sub_region` as features) allows the model to share synoptic weather patterns across stations while learning terrain-specific corrections—and creates a seamless path to expanding to a full 0.25° grid in Phase 2.

---

## 3. Open-Source Data Sources Specification

### 3.1 Input Weather Models (Multi-Model Core)

Combining models with different physics, horizontal resolutions, and architectures (NWP + AI) maximizes ensemble skill and spread quality:

| Model | Type | Resolution | Forecast Cycles | Max Horizon | Key Value for NW India |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **ECMWF IFS** | Physics NWP | 0.25° (~25 km) | 00, 06, 12, 18 UTC | 10–15 days | Best overall Days 4–7 skill; strongest on Western Disturbances & synoptic troughs |
| **ECMWF AIFS** | AI Weather | 0.25° (~25 km) | 00, 06, 12, 18 UTC | 10–15 days | Distinct error structure from physics NWP; large RMSE reduction when blended with IFS/GFS |
| **NOAA GFS** | Physics NWP | 0.25° (~25 km) | 00, 06, 12, 18 UTC | 16 days | Deepest open historical archive; strong convective/monsoon moisture signals |
| **DWD ICON** | Physics NWP | ~13 km global | 00, 06, 12, 18 UTC | 7.5 days | Highest global resolution; noticeably better terrain & Himalayan orographic rain |
| **CMC GEM** | Physics NWP | ~15 km global | 00, 12 UTC | 10 days | Independent dynamical core; improves cross-model spread estimation |

#### Critical Rule: Lead-Time-Aligned Historical Forecasts
Training on "Day 0" stitched historical forecasts causes severe degradation on Days 4–7 in live operation because the model never sees realistic forecast decay. We use a **3-tier open-source strategy**:

1. **MVP Historical Training Archive (Fastest Start):**
   - **Open-Meteo Previous Runs API** (`previous-runs-api.open-meteo.com`): Provides actual archived Day 0, Day 1, …, Day 7 previous-run forecasts for IFS, GFS, ICON, and GEM directly at station coordinates.
   - **Dynamical.org Open Zarr Archives** (`noaa-gfs-forecast`, `noaa-gefs-forecast` on public cloud storage) & **AWS Open Data (`noaa-gfs-bdp-pds`)**: Provides multi-year 3-hourly lead-time archives back to 2021+ for deeper monsoon/winter sample sizes.
2. **Optional Deep Backfill (Multi-Year Hindcast):**
   - **ECMWF TIGGE Archive** (6-hourly multi-model archive from 2006–present across ECMWF, NCEP, CMC, UKMO) for long-term extreme-event training.
3. **Live Self-Archiving (Start Immediately):**
   - Run a scheduled twice-daily (`00Z` & `12Z`) ingestion job that archives raw live forecasts from **Open-Meteo Forecast API** and/or **ECMWF/NOAA/DWD Open Data** directly into local Parquet. This guarantees 100% training–serving parity and automatically builds history for newer models like **ECMWF AIFS**.

---

### 3.2 Ground Truth Targets (Variable-Specific Strategy)

Different variables have different observation quality in NW India. Using the right ground truth per variable prevents training on noisy labels:

| Target Variable | Primary Ground Truth | Secondary / Gap-Fill & Benchmark | Rationale |
| :--- | :--- | :--- | :--- |
| **2m Temperature (`t2m`)** | **NOAA ISD / Meteostat** (METAR/SYNOP station observations) | **ERA5-Land** (0.1° / ~9 km) | Airport & IMD SYNOP stations report high-quality 1h/3h temperature; captures real urban heat island & winter fog cold pools missed by coarse grids. |
| **10m Wind Speed (`ws10m`)** | **NOAA ISD / Meteostat** (station anemometers) | **ERA5-Land** (0.1°) | Station truth captures real local roughness/valley channeling; apply QC to drop stuck zeros or missing flags. |
| **3-Hourly Precipitation (`precip_3h`, `pop_3h`)** | **NASA GPM IMERG v07** (0.1°, 30-min aggregated to 3-hourly; satellite + rain gauge merged) + **ERA5-Land** | **IMD 0.25° Daily Gridded Rainfall** (`imdlib`, gauge-based) for 24h verification | Indian METAR/ISD stations often omit 3-hourly rainfall amounts or report only 6h/24h totals. GPM IMERG provides clean, continuous 3-hourly rainfall across all 25 locations including remote Himalayan valleys, while IMD gridded gauges validate 24h monsoon bias. |

> **MVP Option:** For the very first end-to-end prototype, **Open-Meteo Historical Weather API (ERA5-Land 0.1°)** + **Meteostat station obs** can bootstrap all 3 targets in minutes with zero manual GRIB/HDF5 downloads; **GPM IMERG** and **IMD gridded verification** plug into the exact same observation schema as Stage 1B.

---

### 3.3 Historical Climatology (30-Year Normals)

- **Source:** **ERA5-Land (1995–2024, 30 years)** at each station coordinate (plus station-specific ISD climatology for `t2m`/`ws10m` where ≥20 clean years exist).
- **Computation:** For each `(station_id, day_of_year ∈ 1..366, utc_hour ∈ {0,3,6,9,12,15,18,21})`, pool a **±7-day circular calendar window** (15 days × 30 years = 450 samples per slot) to compute:
  - `t2m_clim_mean`, `t2m_clim_std`, `t2m_clim_p10`, `t2m_clim_p50`, `t2m_clim_p90`
  - `ws10m_clim_mean`, `ws10m_clim_std`, `ws10m_clim_p90`
  - `precip_3h_clim_mean`, `precip_3h_clim_p90`, `precip_3h_clim_p99`
  - `pop_3h_clim_0p1` (empirical frequency of `precip_3h >= 0.1 mm`) and `pop_3h_clim_5p0` (`>= 5.0 mm`)

---

## 4. Canonical Data Schemas & Storage Design

All data is stored locally as **partitioned Apache Parquet** files and queried via **DuckDB / Polars** (fast, SQL-capable, runs comfortably on a 16 GB laptop CPU).

### 4.1 Time & Unit Conventions (Strict)
- **Internal Timezone:** All timestamps stored strictly in **UTC** (`TIMESTAMP WITH TIME ZONE` or naive UTC named `*_utc`). Convert to **IST (`UTC+05:30`)** only in the final serving/UI layer.
- **3-Hourly Grid:** `valid_time_utc` hour must be in `{00, 03, 06, 09, 12, 15, 18, 21}`.
- **Lead Time:** `lead_hours = int((valid_time_utc - init_time_utc) / 3600)`, strictly in `{3, 6, 9, ..., 168}` (56 steps).
- **Units:**
  - Temperature & Dewpoint: `°C`
  - Precipitation: `mm` (**trailing 3-hour accumulation** over `(valid_time_utc - 3h, valid_time_utc]`)
  - Wind speed (`ws10m`, `u10`, `v10`): `m/s`
  - Pressure (`mslp`): `hPa`
  - Relative Humidity & Cloud Cover: `%` (`0–100`)

### 4.2 Core Parquet Tables

#### 1. `data/static/stations.parquet` (25 rows)
| Column | Type | Description |
| :--- | :--- | :--- |
| `station_id` | `string` | Canonical ID (e.g., `IN_DEL_VIDP`, `IN_JAI_VIJP`, `IN_LEH_VILH`) |
| `name`, `state`, `sub_region` | `string` | Human name, Indian state, climatic sub-region (`igp`, `thar`, `foothills`, `high_himalaya`) |
| `wmo_id`, `icao_id`, `meteostat_id` | `string` | External station lookup IDs |
| `lat`, `lon`, `elevation_m` | `float32` | True station coordinates and elevation |
| `elev_delta_<model>_m` | `float32` | `elevation_m - model_grid_elevation_m` (key lapse-rate feature) |
| `dist_himalaya_km`, `urban_frac` | `float32` | Terrain/microclimate static descriptors |

#### 2. `data/climatology/climatology_3h.parquet` (`25 × 366 × 8 = 73,200` rows, ~4 MB)
- **Primary Key:** `(station_id, day_of_year, utc_hour)`
- **Columns:** All 30-year normals (`*_clim_mean`, `*_clim_std`, `*_clim_p10/p50/p90/p99`, `pop_3h_clim_*`).

#### 3. `data/raw_forecasts/model=<model>/year=<yyyy>/month=<mm>.parquet`
- **Primary Key:** `(station_id, init_time_utc, lead_hours)`
- **Columns:** `valid_time_utc`, `t2m`, `precip_3h`, `ws10m`, plus **auxiliary NWP predictors** (high-value covariates):
  - `dewpoint_2m`, `rh_2m` (critical for IGP fog & monsoon moisture)
  - `u10`, `v10` (wind direction separates dry NW desert winds from moist Bay of Bengal easterlies!)
  - `mslp` (mean sea-level pressure — tracks Western Disturbances & monsoon depressions)
  - `cloud_cover`, `shortwave_rad` (diurnal heating control)

#### 4. `data/observations/source=<src>/year=<yyyy>.parquet`
- **Primary Key:** `(station_id, valid_time_utc)`
- **Columns:** `t2m_obs`, `ws10m_obs`, `precip_3h_obs`, `dewpoint_2m_obs`, `qc_flag`.

#### 5. `data/features/train_matrix_year=<yyyy>.parquet`
- Wide table indexed by `(station_id, init_time_utc, lead_hours, valid_time_utc)` with all engineered features + target columns (`t2m_obs`, `ws10m_obs`, `precip_3h_obs`, `rain_flag_0p1`).

---

## 5. Feature Engineering Specification

| Feature Family | Concrete Features | Meteorological Purpose |
| :--- | :--- | :--- |
| **A. Raw Multi-Model Predictors** | Per-model `t2m`, `precip_3h`, `ws10m`, `dewpoint_2m`, `rh_2m`, `u10`, `v10`, `mslp`, `cloud_cover`, `shortwave_rad` | Core physical signal from each NWP & AI model |
| **B. Temporal Tendency (Within Forecast)** | `t2m(t) - t2m(t-3h)`, `t2m(t+3h) - t2m(t)`, `mslp(t) - mslp(t-6h)`, `precip_6h_sum`, `precip_24h_sum` | Detects approaching fronts, diurnal heating rate, and passing rain bands (compensates for timing phase errors!) |
| **C. Cross-Model Ensemble Stats** | `ens_mean`, `ens_median`, `ens_std` (spread), `ens_min`, `ens_max`, `ens_iqr`, `ifs_minus_gfs`, `n_models_available`, `frac_models_rain_0p1`, `frac_models_rain_2p0` | Captures consensus, forecast uncertainty, and model disagreement |
| **D. Climatology & Anomalies** | `clim_mean`, `clim_std`, `clim_p10`, `clim_p90`, `pop_3h_clim_0p1`, `anom = ens_mean - clim_mean`, `z_anom = anom / clim_std`, `precip_ratio = ens_precip / (clim_precip + 0.1)` | Anchors Days 5–7 skill toward realistic climatology and flags heatwave/cold-wave extremes |
| **E. Recent Observed Bias (Zero-Leakage)** | Per-model rolling 24h & 72h mean error `(fcst - obs)` computed strictly from `obs_time <= init_time_utc - 2h`; latest observed anomaly `(obs_latest - clim_mean)` | Crucial for multi-day persistent regimes like Delhi/Punjab winter fog or prolonged heatwaves |
| **F. Time, Lead & Static Geography** | `lead_hours`, `lead_day`, `sin/cos(day_of_year)`, `sin/cos(utc_hour)`, `season_id`, `lat`, `lon`, `elevation_m`, `elev_delta_<model>_m`, `sub_region` | Allows lead-dependent model weighting and Himalayan/desert local bias correction |

> **Strict Anti-Leakage Rule:** Every feature for a forecast initialized at `init_time_utc` may only use (1) forecasts initialized at or before `init_time_utc`, (2) observations timestamped at `<= init_time_utc - 2h`, and (3) 30-year climatology computed exclusively from years **prior** to the validation/test period (or 1995–2023 fixed baseline).

---

## 6. Modeling Architecture

### 6.1 Mandatory Benchmarks (Must Beat Every One)
Before trusting any ML model, compute and log metrics for:
1. **Climatology Baseline** (`clim_mean`, `pop_3h_clim_0p1`)
2. **Each Individual Raw Model** (IFS, AIFS, GFS, ICON, GEM)
3. **Equal-Weight Multi-Model Ensemble Mean (EM)**

### 6.2 Phase 1 ML Models (LightGBM Primary, CatBoost Comparison)

Why gradient-boosted decision trees (LightGBM / CatBoost) for Phase 1?
- **Native missing-value support:** Handles delayed/offline models gracefully in live production and historical gaps (e.g., AIFS starting later than GFS).
- **Strong nonlinear interactions:** Naturally learns rules like *"when `sub_region == igp`, `season == winter`, `rh_2m > 85%`, and `recent_bias > +2°C`, cool the daytime temperature forecast"*.
- **Fast on laptop CPU:** Training all models across 25 stations × 3 years (~2–4M rows) takes minutes, enabling rapid iteration.

#### Model 1: 2m Temperature (`t2m`) — Residual Quantile + Mean Regression
- **Target Formulation (Residual Learning):**
  $$y_{\text{res}} = T_{\text{obs}} - T_{\text{ens\_mean}}$$
  Predicting the *correction* rather than raw temperature allows the model to extrapolate safely during unprecedented 49°C heatwaves or extreme cold waves because the tree only predicts the bounded bias adjustment.
- **Outputs:**
  - `t2m_mean`: LightGBM (`objective="regression"` / Huber) → $\hat{T} = T_{\text{ens\_mean}} + \hat{y}_{\text{res}}$
  - `t2m_p10`, `t2m_p50`, `t2m_p90`: LightGBM (`objective="quantile"`, $\alpha \in \{0.1, 0.5, 0.9\}$)

#### Model 2: 3-Hourly Precipitation (`pop_3h`, `precip_3h`) — Two-Stage Hurdle Architecture
Precipitation is zero-inflated and heavily right-skewed, so a single MSE regressor severely underpredicts monsoon rain and outputs noisy drizzle everywhere.
- **Stage 1A — Rain Occurrence Classifier (`pop_3h`):**
  - Binary target: $\mathbb{I}(\text{precip}_{3\text{h}} \ge 0.1\text{ mm})$
  - LightGBM (`objective="binary"` log-loss) + **Isotonic Regression calibration** fitted on a dedicated calibration fold.
- **Stage 1B — Heavy Rain Alert Classifier (`pop_heavy_3h`, optional high value for Himalayas/monsoon):**
  - Binary target: $\mathbb{I}(\text{precip}_{3\text{h}} \ge 5.0\text{ mm})$
- **Stage 2 — Conditional Rain Amount (`precip_3h_cond`):**
  - Trained on wet intervals (`precip_3h >= 0.1 mm`) using target $z = \log(1 + \text{precip}_{3\text{h}})$ (plus benchmark against full-dataset **Tweedie regression** `tweedie_variance_power=1.4`).
  - Predicts conditional median (`P50`), upper bound (`P90`), and expected amount:
    $$\widehat{\text{precip}}_{3\text{h}} = \hat{p}_{\text{wet}} \cdot \max\bigl(0, \exp(\hat{z}_{\text{cond}}) - 1\bigr)$$

#### Model 3: 10m Wind Speed (`ws10m`) — Residual / Tweedie Quantile Regression
- **Target:** Residual `ws10m_obs - ws10m_ens_mean` (clamped at `>= 0` after reconstruction), compared against direct Tweedie / quantile regression (`P10`, `P50`, `P90`).
- **Key Features:** `u10`, `v10` vector components from all models + local `mslp` tendency + `elevation_m` + `sub_region`.

### 6.3 Horizon Stratification (Lead-Time Buckets)
We benchmark two training setups on validation data and keep the winner:
- **Option A (Unified):** Single model per target across all 56 lead steps with `lead_hours` as a feature.
- **Option B (3 Horizon Buckets — Expected Winner):**
  - **Short-Range (`+3h` to `+48h`, Days 1–2):** Heavily exploits recent station bias, diurnal timing, and high-res ICON.
  - **Medium-Range (`+51h` to `+108h`, Days 3–4):** Balanced synoptic multi-model blend.
  - **Extended-Range (`+111h` to `+168h`, Days 5–7):** Shifts weight toward ECMWF IFS/AIFS + climatology reversion + wider uncertainty bands.

### 6.4 Post-Processing Rules
1. **Quantile Non-Crossing:** Enforce `P10 <= P50 <= P90` via isotonic projection/sorting.
2. **Physical Bounds:** `precip_3h >= 0`, `ws10m >= 0`, `0 <= pop_3h <= 1`.
3. **Daily Rollups (Derived):** Automatically derive 7-day daily summaries (Daily Min/Max Temp, 24h Total Rain, Daily Max PoP, Peak Wind) in **IST (`00:00–24:00 IST`)** alongside the raw 3-hourly feed.

---

## 7. Deep Accuracy Engineering (Maximizing 7-Day Skill in NW India)

A standard tabular ensemble over surface forecasts typically cuts raw RMSE by **10–20%**. Pushing further to **25–40%+ error reduction** (especially on NW India's hardest regimes: Delhi/IGP winter fog, Thar heatwaves, Western Disturbances, and Himalayan orographic rain) requires seven targeted upgrades layered on top of Phase 1:

### 7.1 High-Impact Meteorological Predictors (Biggest ROI)
1. **Upper-Air Synoptic Predictors (from GFS / ECMWF Open Data):**
   - **850 hPa Temp & Winds (`t850`, `u850`, `v850`):** Computes **boundary-layer inversion strength (`t850 - t2m`)** — the single strongest predictor for persistent Indo-Gangetic Plains winter fog and cold days (where raw surface NWP over-predicts daytime highs by 3–6°C).
   - **500 hPa Geopotential Height (`z500`) & Temp (`t500`):** Tracks approaching **Western Disturbances (WDs)** 3–6 days ahead across Pakistan, J&K, Punjab, and Uttarakhand.
   - **700 hPa RH (`rh700`), Total Column Water Vapor (`tcwv`), and CAPE/CIN:** Sharply separates dry pre-monsoon heat from deep convective storms (*Andhi*) and active monsoon bursts.
   - **Soil Moisture & Boundary-Layer Height (`pblh`):** Controls peak afternoon temperatures in Rajasthan by 2–4°C and captures trapped winter cold pools.
2. **Probabilistic Ensemble Spread Inputs (NOAA GEFS + ECMWF ENS):**
   - Beyond deterministic runs, ingesting ensemble distribution summaries (`ens_mean`, `ens_std`, `ens_p10`, `ens_p90`, `frac_members_rain`) from **NOAA GEFS (31 members)** and **ECMWF ENS (51 members, Open Data)** dramatically improves Days 4–7 skill and probability calibration.
3. **3×3 Spatial Neighborhood Patches (Fixes Precipitation Double-Penalty):**
   - Even for point stations, extracting a `3×3` patch (`±0.5°` around each station) for precipitation, `mslp`, and `z500` (computing neighborhood `max`, `mean`, `std`, and N–S / E–W pressure gradients) eliminates timing/location miss penalties when a model places a Himalayan or monsoon storm 20 km off-station.
4. **Upwind / Cross-Station Synoptic Gradients:**
   - NW India weather travels along well-defined corridors (W→E for WDs: Srinagar/Amritsar → Delhi/Dehradun; SE→NW for monsoon lows: Bareilly/Kota → Jaipur/Delhi). Cross-station pressure differences (e.g., Thar heat-low depth) give strong 24–72h wind and rain signals.

### 7.2 Run-to-Run Consistency & Diurnally-Matched Online Bias
- **Run-to-Run Forecast Jumps:** Compute `fcst(init_t) - fcst(init_t - 12h)` and `fcst(init_t) - fcst(init_t - 24h)` for the exact same `valid_time_utc`. Persistent multi-run trends carry far higher confidence than oscillating runs.
- **Diurnally-Matched Exponentially Weighted Bias:** Instead of a single flat 72h bias, maintain an EWMA error tracker per `(station_id, model, utc_hour)` over the past 7–14 days. Separating `00 UTC` (early morning minimum/fog) bias from `09 UTC` (afternoon maximum) bias prevents morning fog errors from distorting afternoon temperature corrections.
- **IMD Live Observation Anchor:** Use real-time **IMD station temperatures** (`mausam.imd.gov.in` / `city.imd.gov.in`) as a live bias anchor for Hours 3–36, and archive IMD's official 7-day city forecasts as an optional meta-feature once enough history accumulates.

### 7.3 Advanced Multi-Family Modeling & Physics-Consistent Post-Processing
- **Multi-Family Stacking (Diversity Beats Any Single Model):**
  - Combine three distinct architectures via an out-of-fold ridge/linear meta-learner (per horizon bucket):
    1. **LightGBM** (leaf-wise GBDT — sharp regime thresholds)
    2. **CatBoost** (oblivious trees — strong regularization against noisy outliers & station categoricals)
    3. **Distributional Neural Network (DRN with Station Embeddings, trained directly on CRPS):** Outputs parametric distributions (Normal for `t2m`, Censored Shifted Gamma for `precip_3h`, Truncated Normal for `ws10m`), providing smoother Days 4–7 skill and better tail calibration than standalone trees.
- **Temporal Sequence Refinement (2nd-Stage 1D-CNN / Temporal Smoother):**
  - Independent per-step trees can produce slightly jagged 3-hourly curves. A lightweight temporal head across the 56 lead steps enforces physical diurnal smoothness and shares timing uncertainty across adjacent 3-hour windows for passing rain bands.
- **Extreme-Event Sample Weighting:** Up-weight rare high-impact weather (`|z_anom| > 1.5` for heatwaves/cold waves, and `precip_3h >= 5 mm`) slightly during training so MAE/RMSE optimization doesn't smooth away 47°C Rajasthan peaks or Himalayan heavy rain events.
- **Vector Wind Modeling:** Predict `(u10, v10)` vector components alongside scalar `ws10m` to preserve valley channeling and monsoon wind shifts.

### 7.4 Regime-Based Error Diagnostics (Continuous Improvement Loop)
Every model iteration must be audited on the **top 5% worst errors** sliced into 4 NW India stress regimes:
1. **IGP Dense Winter Fog / Cold Days** (Dec–Jan: Delhi, Amritsar, Chandigarh, Ambala)
2. **Thar Extreme Heatwaves** (May–Jun: >44°C in Jaisalmer, Barmer, Bikaner, Jodhpur, Delhi)
3. **Himalayan Orographic Heavy Rain** (Jul–Aug: Dharamshala, Shimla, Dehradun, Joshimath)
4. **Western Disturbance Winter Storms** (Jan–Mar: Srinagar, Leh, Bhuntar, Jammu)

---

## 8. Web Application & Live IMD City Temperature Integration

To make forecasts immediately actionable and verifiable, the project includes a **lightweight web dashboard** that blends our 7-day 3-hourly ML predictions with **live major-city temperature data from the India Meteorological Department (IMD)**.

### 8.1 IMD Data Integration (`src/nw_weather/ingest/imd_client.py`)
IMD publishes public structured JSON feeds keyed by WMO station ID (e.g., `42182` = New Delhi Safdarjung, `42348` = Jaipur, `42105` = Chandigarh, `42071` = Amritsar, `42339` = Jodhpur, `42111` = Dehradun, `42083` = Shimla, `42027` = Srinagar, `42056` = Jammu, `42016` = Leh):

| Feed | Official IMD Endpoint | Data Retrieved | Refresh & Caching |
| :--- | :--- | :--- | :--- |
| **Current Surface Weather** | `https://mausam.imd.gov.in/api/current_wx_api.php?id=<WMO_ID>` | Live temperature, RH, wind speed/direction, sunrise/sunset | Poll every 30 min; cached locally in Parquet/DuckDB |
| **City Max/Min & 7-Day Forecast** | `https://city.imd.gov.in/api/cityweather.php?id=<WMO_ID>` *(or `api.imd.gov.in/api/v1/cityforecast` when JWT gateway token is configured)* | `Today_Max_temp`, `Today_Min_temp`, `Today_Max_Departure_from_Normal`, `Past_24_hrs_Rainfall`, `RH_0830/1730`, plus IMD's official 7-day daily Max/Min forecast | Poll every 3 hours; cached + archived daily for verification |

- **Dual Role of IMD Data:**
  1. **Webpage Display:** Shows official **IMD Live Temp**, **Today's IMD Max/Min & Normal Departure**, and **IMD Official 7-Day Daily Forecast** side-by-side with our 3-hourly ML forecast.
  2. **Model & Verification Asset:** Every polled snapshot is persisted to `data/observations/source=imd/` so it feeds live bias correction (Hours 3–36) and our rolling **Model vs. IMD Official Forecast** accuracy scoreboard.
- **Fault Tolerance:** Strict timeouts (8s), exponential backoff, and graceful cache fallback so the webpage never breaks if an IMD endpoint is slow or temporarily down; UI displays a clear `"IMD updated X min ago"` freshness badge.

### 8.2 Web Architecture (FastAPI + Modern Interactive Frontend)

```mermaid
flowchart LR
    PARQUET["DuckDB / Parquet Lakehouse<br/>(ML Forecasts + Raw NWP + Climatology)"] --> API
    IMD["IMD Public APIs<br/>(Current Temp + City Max/Min)"] -->|"Cached Poller<br/>(30m / 3h)"| CACHE["Local IMD Cache<br/>(Parquet)"]
    CACHE --> API
    API["FastAPI Backend<br/>(REST JSON, UTC -> IST)"] --> UI["Web Dashboard<br/>(Vite + React + ECharts + Leaflet)"]
```

#### Core REST API Endpoints (`src/nw_weather/api/app.py`)
- `GET /api/stations` — All 25 NW India stations with coordinates, elevation, sub-region, latest **IMD live temp**, and today's ML forecast summary.
- `GET /api/forecast/{station_id}` — Full 7-day 3-hourly forecast (56 steps in IST & UTC) with `P10/P50/P90`, rain probability (`pop_3h`), 30-year climatology normal, individual raw models (IFS/AIFS/GFS/ICON/GEM), and overlaid **IMD official daily Max/Min & live temp**.
- `GET /api/imd/major-cities` — Live IMD major-city temperature board across NW India (Current Temp, Today Max/Min, Departure from Normal, Past 24h Rain, last-updated timestamp).
- `GET /api/verification/summary` — Rolling accuracy metrics (MAE, RMSE, Brier Skill Score) sliced by Lead Day (1–7), Sub-Region, and Model vs. IMD.

#### Dashboard Views (4 Focused Panels)
1. **NW India Interactive Map:** All 25 stations plotted over NW India, color-coded by **IMD Live Temperature**, **Forecast Rain Risk**, **Heatwave Anomaly**, or **Model Confidence**, with sub-region filter pills (`IGP`, `Thar`, `Foothills`, `High Himalayas`).
2. **Major Cities IMD vs. ML Comparison Bar:** Compact live table of top NW India cities showing `IMD Live Temp`, `IMD Today Max/Min (vs. Normal)`, `Our ML Today Max/Min`, and `Live Delta`.
3. **City 7-Day 3-Hourly Forecast Explorer (IST):**
   - **Temperature Panel:** Our ML forecast (`P50`) + shaded `P10–P90` uncertainty band + dashed 30-year climatology + toggleable raw NWP lines (`IFS`, `AIFS`, `GFS`, `ICON`, `GEM`) + **IMD official Max/Min markers**.
   - **Precipitation Panel:** 3-hourly expected & `P90` rain bars + calibrated `PoP (%)` probability curve.
   - **Wind Panel:** 3-hourly 10m wind speed + uncertainty band + wind direction indicators.
   - **Daily Confidence Badges:** High / Medium / Low confidence derived directly from multi-model spread.
4. **Live Verification Scorecard:** Transparent Day 1–7 RMSE/MAE/Brier comparison proving where our ML ensemble beats each raw model and climatology.

---

## 9. Validation & Verification Protocol

### 9.1 Temporal Splitting (Zero Leakage)
- **Never** use random K-Fold splits (weather is strongly autocorrelated across hours and neighboring stations).
- **Purge Gap:** Always leave a **7-day buffer gap** between train and validation/test split boundaries so no forecast horizon overlaps across splits.
- **Split Layout (Example for 3-Year Archive, 2024–2026):**
  - **Train:** Jan 2024 – Dec 2025 (with expanding/rolling seasonal CV across all 4 Indian seasons)
  - **Calibration Slice:** Held-out out-of-fold validation predictions (for PoP isotonic calibration)
  - **Strict Holdout Test:** Jan 2026 – Dec 2026 (full untouched year covering Winter, Pre-Monsoon, SW Monsoon, Post-Monsoon)

### 9.2 Evaluation Matrix & Acceptance Criteria
Every experiment is evaluated **stratified by Lead Day (Day 1 … Day 7) × Sub-Region × Season**:

| Variable | Deterministic Metrics | Probabilistic Metrics | Phase 1 Success Target |
| :--- | :--- | :--- | :--- |
| **`t2m`** | MAE, RMSE, Mean Bias | Pinball Loss, Approx. CRPS, 80% PI Coverage (`P10–P90`) | Beat best single model & raw Ensemble Mean RMSE on **every lead day (Days 1–7)**; ≥15–30% RMSE cut in Himalayas & IGP winter; 75–85% PI coverage |
| **`precip_3h` / `pop_3h`** | 3h & 24h MAE/RMSE, CSI & ETS (`0.1`, `2.5`, `10 mm`) | **Brier Score**, **Brier Skill Score (BSS)**, Reliability Curve | Positive BSS over both climatology and raw multi-model rain fraction; well-calibrated reliability curve |
| **`ws10m`** | MAE, RMSE, Mean Bias | Pinball Loss, 80% PI Coverage | Beat raw Ensemble Mean RMSE on all lead days with near-zero station bias |

---

## 10. Operational Pipeline & Proposed Repository Layout

### 10.1 Live Twice-Daily Inference Flow
- **Schedule:** `05:30 UTC` (`11:00 IST`, using `00Z` NWP runs) and `17:30 UTC` (`23:00 IST`, using `12Z` NWP runs).
- **Resilience:** If any single model feed (e.g., ICON or GEM) is delayed >30 min, the pipeline logs a warning, marks its columns `NaN`, computes ensemble stats over the remaining available models, and still publishes a valid 7-day forecast on schedule.
- **Auto-Verification Loop:** Every live forecast is persisted to `data/predictions/init_date=<yyyy-mm-dd>.parquet`. As observations arrive over the next 7 days, an automated scoring job tracks live MAE/RMSE/Brier drift and flags model regressions (e.g., if an upstream NWP upgrades its physics).

### 10.2 Proposed Workspace Structure

```text
Climate/
├── docs/
│   └── ARCHITECTURE_AND_DATA_SPEC.md   # This document
├── configs/
│   ├── stations_nw_india.yaml          # 25 curated NW India stations + IMD WMO IDs
│   ├── models.yaml                     # Input NWP/AI model endpoints & variable mappings
│   └── training.yaml                   # Hyperparameters, splits, horizon buckets
├── data/                               # Local Parquet lakehouse (gitignored)
│   ├── static/
│   ├── climatology/
│   ├── raw_forecasts/
│   ├── observations/                   # Meteostat/ISD, ERA5-Land, GPM IMERG, IMD snapshots
│   ├── features/
│   └── predictions/
├── src/nw_weather/
│   ├── ingest/
│   │   ├── climatology.py              # ERA5-Land 30-year 3-hourly normals builder
│   │   ├── forecasts_archive.py        # Open-Meteo Previous Runs + Dynamical/GFS backfill
│   │   ├── forecasts_live.py           # Live 00Z/12Z multi-model fetcher + archiver
│   │   ├── imd_client.py               # Live IMD major-city temp + 7d forecast poller/cache
│   │   └── observations.py             # Meteostat/ISD + ERA5-Land + GPM IMERG loader
│   ├── features/
│   │   └── build_features.py           # DuckDB/Polars zero-leakage feature engineering
│   ├── models/
│   │   ├── baselines.py                # Climatology, raw models, equal-weight ensemble
│   │   ├── train_temp.py               # LightGBM/CatBoost residual mean + quantiles
│   │   ├── train_precip.py             # 2-stage calibrated hurdle model
│   │   ├── train_wind.py               # LightGBM/CatBoost wind mean + quantiles
│   │   └── stack_drn.py                # Phase 1B: Distributional NN + multi-family stacker
│   ├── evaluation/
│   │   └── verify.py                   # Lead-day x sub-region x season metrics & plots
│   ├── inference/
│   │   └── predict_7d.py               # Live 7-day 3-hourly forecast generator (UTC & IST)
│   └── api/
│       └── app.py                      # FastAPI backend serving ML forecasts + live IMD data
├── web/                                # Interactive NW India Forecast & IMD Dashboard
│   ├── package.json
│   └── src/
│       ├── components/                 # NW India Map, IMD City Strip, 7d 3h Charts, Scorecard
│       └── App.tsx
├── tests/
│   └── test_no_leakage.py              # Automated anti-leakage & schema assertions
└── pyproject.toml
```

---

## 11. Phase 2 Expansion Roadmap (Station Network → Full 0.25° NW India Grid)

Once Phase 1 beats all raw models across all 25 stations and all 7 lead days:
1. **Grid Ingestion:** Switch raw inputs from point APIs to cloud-native Zarr/GRIB2 slices over `23.5°N–37.0°N, 68.0°E–81.5°E` (~55 × 55 = ~3,000 grid points at 0.25°) using `xarray` + `zarr` + `kerchunk`.
2. **Gridded Targets:** Train gridded models against **ERA5-Land (0.1°)** and **GPM IMERG (0.1°)**, keeping the 25 METAR/SYNOP stations + **IMD gridded gauges** as independent ground-truth anchors.
3. **Spatial Models:** Upgrade from point tabular LightGBM to either **gridded LightGBM with neighborhood spatial statistics** (3×3 / 5×5 patch mean, max, gradient) or a **lightweight Spatio-Temporal U-Net / ConvNeXt post-processor** (GPU-trainable on Colab/single cloud GPU in a few hours).

---

## 12. Recommended Build Sequence (Milestones)

1. **Milestone 1 (Foundation, Data & Live IMD Connector):** Scaffold repo, verify `stations_nw_india.yaml` (25 stations with WMO/IMD IDs), build `imd_client.py` (live IMD major-city temp poller + cache), ingest 30-year ERA5-Land climatology + historical multi-lead forecasts + observations.
2. **Milestone 2 (Baselines & Anti-Leakage):** Build `build_features.py` with automated leakage unit tests and generate the **Lead Day 1–7 Baseline Scorecard** (Climatology vs. GFS vs. IFS vs. ICON vs. GEM vs. Equal Ensemble).
3. **Milestone 3 (Phase 1 Models + Accuracy Boosters):** Train & evaluate `t2m`, `precip_3h`/`pop_3h`, and `ws10m` models; iteratively layer in upper-air predictors (`t850`, `z500`, `tcwv`), 3×3 spatial patches, diurnally-matched online bias, and LightGBM + CatBoost + DRN stacking until every sub-region & lead day beats the raw ensemble.
4. **Milestone 4 (Web Dashboard & Live Operation):** Launch FastAPI backend + interactive NW India web dashboard showing **live IMD major-city temperatures**, **7-day 3-hourly ML forecasts with uncertainty bands**, raw model overlays, and the live verification scorecard.
