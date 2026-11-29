"""Shared data loading and feature engineering for the fraud detection project."""
from pathlib import Path

import numpy as np
import pandas as pd

USECOLS = [
    "trans_date_trans_time", "category", "amt", "gender", "lat", "long",
    "city_pop", "dob", "merch_lat", "merch_long", "is_fraud",
]

NUMERIC_FEATURES = [
    "amt", "log_amt", "hour", "day_of_week", "is_night",
    "age", "log_city_pop", "distance_km",
]
CATEGORICAL_FEATURES = ["category", "gender"]
TARGET = "is_fraud"


def resolve_data_path(path: str | None) -> Path:
    """Use the given path, else the full dataset, else fall back to the demo sample."""
    root = Path(__file__).resolve().parent.parent
    if path:
        return Path(path)
    full = root / "data" / "fraudTrain.csv"
    if full.exists():
        return full
    print("[!] data/fraudTrain.csv not found - using the 30,000-row demo sample.\n"
          "    Results on the sample are NOT reliable. See data/README.md.")
    return root / "data" / "sample_transactions.csv"


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km between two points (vectorised)."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def load_transactions(path) -> pd.DataFrame:
    """Load the CSV and build model-ready features. Sorted by time."""
    df = pd.read_csv(path, usecols=USECOLS,
                     parse_dates=["trans_date_trans_time", "dob"])
    df = df.rename(columns={"trans_date_trans_time": "timestamp"})
    df = df.sort_values("timestamp").reset_index(drop=True)

    df["hour"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.dayofweek
    df["is_night"] = ((df["hour"] >= 22) | (df["hour"] <= 3)).astype(int)
    df["age"] = (df["timestamp"] - df["dob"]).dt.days / 365.25
    df["log_amt"] = np.log1p(df["amt"])
    df["log_city_pop"] = np.log1p(df["city_pop"])
    df["distance_km"] = haversine_km(df["lat"], df["long"],
                                     df["merch_lat"], df["merch_long"])
    return df.drop(columns=["dob", "lat", "long", "merch_lat", "merch_long", "city_pop"])
