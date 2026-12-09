"""Dataset loaders for California Housing (instant benchmark) and Turkey Climate (Open-Meteo)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import requests
from sklearn.datasets import fetch_california_housing

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
RAW_DIR = DATA_DIR / "raw"

# 81 Turkish provincial capitals (exact lat/lon) for real local geospatial benchmarking
TURKEY_PROVINCES = [
    ("Adana", 37.0000, 35.3213), ("Adiyaman", 37.7648, 38.2786), ("Afyonkarahisar", 38.7507, 30.5567),
    ("Agri", 39.7191, 43.0503), ("Amasya", 40.6499, 35.8353), ("Ankara", 39.9334, 32.8597),
    ("Antalya", 36.8969, 30.7133), ("Artvin", 41.1828, 41.8183), ("Aydin", 37.8560, 27.8416),
    ("Balikesir", 39.6484, 27.8826), ("Bilecik", 40.1451, 29.9799), ("Bingol", 38.8854, 40.4966),
    ("Bitlis", 38.4006, 42.1095), ("Bolu", 40.7392, 31.6089), ("Burdur", 37.7203, 30.2908),
    ("Bursa", 40.1885, 29.0610), ("Canakkale", 40.1553, 26.4142), ("Cankiri", 40.6013, 33.6134),
    ("Corum", 40.5506, 34.9556), ("Denizli", 37.7765, 29.0864), ("Diyarbakir", 37.9144, 40.2306),
    ("Edirne", 41.6771, 26.5557), ("Elazig", 38.6810, 39.2264), ("Erzincan", 39.7500, 39.5000),
    ("Erzurum", 39.9043, 41.2679), ("Eskisehir", 39.7767, 30.5206), ("Gaziantep", 37.0662, 37.3833),
    ("Giresun", 40.9128, 38.3895), ("Gumushane", 40.4603, 39.4814), ("Hakkari", 37.5744, 43.7408),
    ("Hatay", 36.2023, 36.1613), ("Isparta", 37.7648, 30.5566), ("Mersin", 36.8121, 34.6415),
    ("Istanbul", 41.0082, 28.9784), ("Izmir", 38.4237, 27.1428), ("Kars", 40.6013, 43.0975),
    ("Kastamonu", 41.3887, 33.7827), ("Kayseri", 38.7312, 35.4787), ("Kirklareli", 41.7333, 27.2167),
    ("Kirsehir", 39.1425, 34.1709), ("Kocaeli", 40.8533, 29.8815), ("Konya", 37.8746, 32.4932),
    ("Kutahya", 39.4167, 29.9833), ("Malatya", 38.3552, 38.3095), ("Manisa", 38.6191, 27.4289),
    ("Kahramanmaras", 37.5858, 36.9371), ("Mardin", 37.3212, 40.7245), ("Mugla", 37.2153, 28.3636),
    ("Mus", 38.7432, 41.5064), ("Nevsehir", 38.6244, 34.7239), ("Nigde", 37.9667, 34.6833),
    ("Ordu", 40.9839, 37.8764), ("Rize", 41.0201, 40.5234), ("Sakarya", 40.7569, 30.3783),
    ("Samsun", 41.2867, 36.3300), ("Siirt", 37.9333, 41.9500), ("Sinop", 42.0231, 35.1531),
    ("Sivas", 39.7477, 37.0179), ("Tekirdag", 40.9833, 27.5167), ("Tokat", 40.3167, 36.5500),
    ("Trabzon", 41.0027, 39.7168), ("Tunceli", 39.1079, 39.5401), ("Sanliurfa", 37.1674, 38.7955),
    ("Usak", 38.6823, 29.4082), ("Van", 38.4891, 43.4089), ("Yozgat", 39.8181, 34.8147),
    ("Zonguldak", 41.4564, 31.7987), ("Aksaray", 38.3687, 34.0370), ("Bayburt", 40.2552, 40.2249),
    ("Karaman", 37.1759, 33.2287), ("Kirikkale", 39.8468, 33.5153), ("Batman", 37.8812, 41.1351),
    ("Sirnak", 37.5164, 42.4611), ("Bartin", 41.6344, 32.3375), ("Ardahan", 41.1105, 42.7022),
    ("Igdir", 39.9167, 44.0333), ("Yalova", 40.6500, 29.2667), ("Karabuk", 41.2061, 32.6204),
    ("Kilis", 36.7184, 37.1212), ("Osmaniye", 37.0742, 36.2478), ("Duzce", 40.8438, 31.1565),
]


def load_california_housing(cache: bool = True) -> Tuple[pd.DataFrame, list[str], str]:
    """Load California Housing dataset with exact duplicate inspection.

    Returns:
        df: Cleaned DataFrame containing features, Latitude, Longitude, and target.
        feature_cols: Non-coordinate tabular feature columns.
        target_col: Target column name ('MedHouseVal').
    """
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = RAW_DIR / "california_housing.parquet"

    if cache and cache_path.exists():
        df = pd.read_parquet(cache_path)
    else:
        bunch = fetch_california_housing(as_frame=True)
        df = bunch.frame.copy()
        # Audit & drop exact duplicate rows before any split to avoid silent leakage
        df = df.drop_duplicates().reset_index(drop=True)
        if cache:
            df.to_parquet(cache_path, index=False)

    target_col = "MedHouseVal"
    coord_cols = {"Latitude", "Longitude"}
    feature_cols = [c for c in df.columns if c not in coord_cols and c != target_col]
    return df, feature_cols, target_col


def _build_turkey_sampling_points(seed: int = 42, extra_per_province: int = 2) -> pd.DataFrame:
    """Create 81 * (1 + extra_per_province) coordinates around the 81 provincial centers.

    With the default download setting (``extra_per_province=1``) this yields 162 points.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for name, lat, lon in TURKEY_PROVINCES:
        rows.append({"Region": name, "Latitude": lat, "Longitude": lon, "IsCenter": 1})
        for idx in range(extra_per_province):
            # Small jitter (~15-35 km) keeping points inside Turkey's geographic bounds
            dlat = float(rng.uniform(-0.22, 0.22))
            dlon = float(rng.uniform(-0.28, 0.28))
            new_lat = float(np.clip(lat + dlat, 36.1, 41.9))
            new_lon = float(np.clip(lon + dlon, 26.3, 44.3))
            rows.append({
                "Region": f"{name}_{idx + 1}",
                "Latitude": round(new_lat, 4),
                "Longitude": round(new_lon, 4),
                "IsCenter": 0,
            })
    return pd.DataFrame(rows)


def download_turkey_climate_openmeteo(
    year: int = 2024,
    extra_per_province: int = 1,
    batch_size: int = 12,
    sleep_sec: float = 2.5,
    max_retries: int = 4,
) -> pd.DataFrame:
    """Fetch real annual solar radiation, temperature, precipitation, and elevation
    across Turkish locations using the free, zero-API-key Open-Meteo Archive API
    with automatic 429 rate-limit backoff.
    """
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = RAW_DIR / f"turkey_climate_{year}.parquet"
    if cache_path.exists():
        return pd.read_parquet(cache_path)

    points = _build_turkey_sampling_points(extra_per_province=extra_per_province)
    records = []

    url = "https://archive-api.open-meteo.com/v1/archive"
    for start in range(0, len(points), batch_size):
        chunk = points.iloc[start : start + batch_size]
        lats = ",".join(f"{x:.4f}" for x in chunk["Latitude"].tolist())
        lons = ",".join(f"{x:.4f}" for x in chunk["Longitude"].tolist())
        params = {
            "latitude": lats,
            "longitude": lons,
            "start_date": f"{year}-01-01",
            "end_date": f"{year}-12-31",
            "daily": "temperature_2m_mean,precipitation_sum,shortwave_radiation_sum,wind_speed_10m_max",
            "timezone": "Europe/Istanbul",
        }
        resp = None
        for attempt in range(max_retries):
            resp = requests.get(url, params=params, timeout=60)
            if resp.status_code == 429:
                wait_s = 15 * (attempt + 1)
                print(f"Open-Meteo 429 rate limit, waiting {wait_s}s...")
                time.sleep(wait_s)
                continue
            resp.raise_for_status()
            break
        if resp is None or resp.status_code == 429:
            raise RuntimeError("Open-Meteo rate limit exceeded after retries.")
        payload = resp.json()
        if isinstance(payload, dict):
            payload = [payload]

        for (_, row), item in zip(chunk.iterrows(), payload):
            daily = item.get("daily", {})
            rad = np.array(daily.get("shortwave_radiation_sum", []), dtype=float)
            temp = np.array(daily.get("temperature_2m_mean", []), dtype=float)
            precip = np.array(daily.get("precipitation_sum", []), dtype=float)
            wind = np.array(daily.get("wind_speed_10m_max", []), dtype=float)

            # Convert MJ/m^2 daily sum to annual kWh/m^2 (1 kWh = 3.6 MJ)
            annual_solar_kwh = float(np.nansum(rad) / 3.6)
            records.append({
                "Region": row["Region"],
                "Latitude": float(row["Latitude"]),
                "Longitude": float(row["Longitude"]),
                "Elevation_m": float(item.get("elevation", np.nan)),
                "MeanTemp_C": float(np.nanmean(temp)),
                "TempStd_C": float(np.nanstd(temp)),
                "AnnualPrecip_mm": float(np.nansum(precip)),
                "MeanMaxWind_kmh": float(np.nanmean(wind)),
                "annual_solar_kwh_m2": annual_solar_kwh,
            })

        time.sleep(sleep_sec)

    df = pd.DataFrame(records).dropna().reset_index(drop=True)
    df.to_parquet(cache_path, index=False)
    return df


def load_turkey_climate(year: int = 2024) -> Tuple[pd.DataFrame, list[str], str]:
    """Load cached Turkey climate dataset (downloads from Open-Meteo if not cached)."""
    df = download_turkey_climate_openmeteo(year=year)
    target_col = "annual_solar_kwh_m2"
    exclude = {"Region", "Latitude", "Longitude", target_col}
    feature_cols = [c for c in df.columns if c not in exclude]
    return df, feature_cols, target_col


def load_dataset(name: str) -> Tuple[pd.DataFrame, list[str], str]:
    """Unified dataset loader by name."""
    if name == "california_housing":
        return load_california_housing()
    if name == "turkey_climate":
        return load_turkey_climate()
    raise ValueError(f"Unknown dataset: {name}. Choose 'california_housing' or 'turkey_climate'.")
