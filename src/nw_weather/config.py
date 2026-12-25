"""Configuration loader and canonical workspace paths."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIGS_DIR = PROJECT_ROOT / "configs"
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "models_artifacts"

SUB_REGIONS = ["igp", "thar", "foothills", "high_himalaya"]


@dataclass(frozen=True)
class Station:
    station_id: str
    name: str
    state: str
    sub_region: str
    lat: float
    lon: float
    elevation_m: float
    imd_id: str
    is_major_city: bool
    icao_id: str = ""


def ensure_dirs() -> None:
    for rel in [
        "static",
        "climatology",
        "raw_forecasts",
        "live_forecasts",
        "observations",
        "imd",
        "features",
        "predictions",
        "verification",
    ]:
        (DATA_DIR / rel).mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)


def load_stations() -> list[Station]:
    with (CONFIGS_DIR / "stations_nw_india.yaml").open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)["stations"]
    return [Station(**item) for item in raw]


def load_stations_df() -> pd.DataFrame:
    stations = load_stations()
    df = pd.DataFrame([s.__dict__ for s in stations])
    df["sub_region_code"] = df["sub_region"].map({r: i for i, r in enumerate(SUB_REGIONS)})
    return df


def load_models_config() -> dict[str, Any]:
    with (CONFIGS_DIR / "models.yaml").open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)
