"""Module 1 - sensor data handling.

Defines the one CSV format everyone (ESP32, backend, notebooks) uses, validates
incoming readings, cleans logged data and builds the features/target for the
moisture predictor.

CSV columns (fixed order):
    timestamp, soil_moisture, temperature, humidity, light, watering, plant_id

Units:
    timestamp      "YYYY-MM-DD HH:MM" local time (IST), one clock for everything
    soil_moisture  % (0-100, calibrated: 0 = dry air, 100 = in water)
    temperature    deg C
    humidity       % RH
    light          lux
    watering       0 = pump OFF, 1 = pump ON during this interval
    plant_id       e.g. "P01"
"""
from __future__ import annotations

import csv
import os
from datetime import datetime

import pandas as pd

COLUMNS = ["timestamp", "soil_moisture", "temperature", "humidity",
           "light", "watering", "plant_id"]
TIME_FORMAT = "%Y-%m-%d %H:%M"

# Physically plausible ranges. Anything outside is treated as a sensor fault.
VALID_RANGES = {
    "soil_moisture": (0.0, 100.0),
    "temperature": (0.0, 60.0),
    "humidity": (0.0, 100.0),
    "light": (0.0, 120000.0),
}


class InvalidReading(ValueError):
    pass


def validate_reading(raw: dict) -> dict:
    """Validate one reading (e.g. the JSON an ESP32 POSTs). Returns a clean dict
    in COLUMNS order or raises InvalidReading with a readable message."""
    missing = [c for c in COLUMNS if c not in raw and c != "timestamp"]
    if missing:
        raise InvalidReading(f"missing fields: {', '.join(missing)}")

    out = {}
    ts = raw.get("timestamp")
    if ts in (None, ""):
        out["timestamp"] = datetime.now().strftime(TIME_FORMAT)  # server time
    else:
        try:
            out["timestamp"] = datetime.strptime(str(ts)[:16], TIME_FORMAT).strftime(TIME_FORMAT)
        except ValueError:
            raise InvalidReading(f"timestamp must be '{TIME_FORMAT}', got {ts!r}")

    for field, (lo, hi) in VALID_RANGES.items():
        try:
            value = float(raw[field])
        except (TypeError, ValueError):
            raise InvalidReading(f"{field} is not a number: {raw[field]!r}")
        if not lo <= value <= hi:
            raise InvalidReading(f"{field}={value} outside valid range [{lo}, {hi}]")
        out[field] = round(value, 2)

    if str(raw["watering"]) not in ("0", "1"):
        raise InvalidReading("watering must be 0 or 1")
    out["watering"] = int(raw["watering"])

    pid = str(raw["plant_id"]).strip()
    if not pid:
        raise InvalidReading("plant_id is empty")
    out["plant_id"] = pid
    return {c: out[c] for c in COLUMNS}


def append_reading(path: str, reading: dict) -> None:
    """Append one validated reading to the CSV, writing the header if new."""
    new_file = not os.path.exists(path) or os.path.getsize(path) == 0
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        if new_file:
            writer.writeheader()
        writer.writerow(reading)


def load_readings(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        return pd.DataFrame(columns=COLUMNS)
    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"], format=TIME_FORMAT, errors="coerce")
    return df


def clean_readings(df: pd.DataFrame, freq: str = "10min", max_gap: int = 3) -> pd.DataFrame:
    """Clean logged data per plant:
    - drop bad timestamps, duplicates and out-of-range values
    - resample to a fixed interval (mean of sensors, max of watering)
    - fill short gaps (<= max_gap intervals) by interpolation; longer gaps stay NaN
      and are dropped, so the model never learns from invented data.
    """
    df = df.dropna(subset=["timestamp"]).copy()
    for field, (lo, hi) in VALID_RANGES.items():
        df[field] = pd.to_numeric(df[field], errors="coerce")
        df.loc[(df[field] < lo) | (df[field] > hi), field] = float("nan")
    df["watering"] = pd.to_numeric(df["watering"], errors="coerce").fillna(0).clip(0, 1)
    df = df.drop_duplicates(subset=["plant_id", "timestamp"]).sort_values("timestamp")

    parts = []
    sensors = list(VALID_RANGES)
    for pid, g in df.groupby("plant_id"):
        g = g.set_index("timestamp")
        r = g[sensors].resample(freq).mean()
        r["watering"] = g["watering"].resample(freq).max().fillna(0).astype(int)
        r[sensors] = r[sensors].interpolate(limit=max_gap, limit_area="inside")
        r = r.dropna(subset=sensors)
        r["plant_id"] = pid
        parts.append(r.reset_index())
    if not parts:
        return pd.DataFrame(columns=COLUMNS)
    return pd.concat(parts, ignore_index=True)[COLUMNS]


FEATURES = ["current_moisture", "temperature", "humidity", "light",
            "previous_moisture", "moisture_change", "watering_recently"]


def build_features(df: pd.DataFrame, freq_minutes: int = 10,
                   horizon_hours: float = 6, recent_hours: float = 2,
                   no_watering_in_window: bool = True) -> pd.DataFrame:
    """Turn cleaned readings into the moisture-predictor table.
    Target = soil moisture `horizon_hours` ahead. Expects output of clean_readings().
    """
    steps_ahead = int(horizon_hours * 60 / freq_minutes)
    recent_steps = max(1, int(recent_hours * 60 / freq_minutes))
    parts = []
    for pid, g in df.sort_values("timestamp").groupby("plant_id"):
        g = g.copy()
        g["current_moisture"] = g["soil_moisture"]
        g["previous_moisture"] = g["soil_moisture"].shift(1)
        g["moisture_change"] = g["current_moisture"] - g["previous_moisture"]
        g["watering_recently"] = g["watering"].rolling(recent_steps, min_periods=1).max()
        # Only keep targets that are exactly horizon ahead (no jump across a gap).
        future_ts = g["timestamp"].shift(-steps_ahead)
        exact = (future_ts - g["timestamp"]) == pd.Timedelta(minutes=freq_minutes * steps_ahead)
        g["future_moisture"] = g["soil_moisture"].shift(-steps_ahead).where(exact)
        # Target = "moisture if we DON'T water". Drop windows where the pump ran
        # in (t, t+horizon] - that's what the irrigation logic needs to know.
        water_ahead = (g["watering"][::-1].rolling(steps_ahead, min_periods=1).max()[::-1]
                       .shift(-1).fillna(0))
        if no_watering_in_window:
            g.loc[water_ahead > 0, "future_moisture"] = float("nan")
        parts.append(g)
    out = pd.concat(parts, ignore_index=True) if parts else df.iloc[0:0]
    return out.dropna(subset=FEATURES + ["future_moisture"])
