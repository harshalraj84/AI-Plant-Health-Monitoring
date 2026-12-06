"""Flask backend: receives ESP32 readings, runs ML + PHI + irrigation logic,
answers the ESP32 with a pump command, and serves the dashboard.

Run:  python backend/app.py      (then open http://<laptop-ip>:5000)
API contract: see docs/api.md
"""
from __future__ import annotations

import csv
import json
import os
from datetime import datetime

import pandas as pd
from flask import Flask, jsonify, render_template, request

import irrigation
import phi as phi_mod
import sensor
from model import LeafClassifier, MoisturePredictor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "sensor_data")
READINGS_CSV = os.environ.get("READINGS_CSV", os.path.join(DATA, "readings.csv"))
DECISIONS_CSV = os.environ.get("DECISIONS_CSV", os.path.join(DATA, "decisions.csv"))
LEAF_STATE = os.path.join(DATA, "leaf_state.json")

# A/B experiment: which strategy controls which plant. Edit to match your pots.
STRATEGY = {"P01": "ai", "P02": "threshold"}
PUMP_ML_PER_S = 8.0   # measure your pump: run 10 s into a measuring cup, divide.

DECISION_COLS = ["timestamp", "plant_id", "strategy", "soil_moisture", "predicted_moisture",
                 "phi", "soil_score", "env_score", "leaf_score", "leaf_status",
                 "water", "duration_s", "water_ml", "reason"]

app = Flask(__name__)
predictor = MoisturePredictor()
classifier = LeafClassifier()


def _load_leaf_state() -> dict:
    if os.path.exists(LEAF_STATE):
        with open(LEAF_STATE) as f:
            return json.load(f)
    return {}


def _save_leaf_state(state: dict) -> None:
    os.makedirs(os.path.dirname(LEAF_STATE), exist_ok=True)
    with open(LEAF_STATE, "w") as f:
        json.dump(state, f, indent=2)


def _log_decision(row: dict) -> None:
    new = not os.path.exists(DECISIONS_CSV)
    with open(DECISIONS_CSV, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=DECISION_COLS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k) for k in DECISION_COLS})


def _minutes_since_last_watering(plant_id: str, now: datetime) -> float | None:
    if not os.path.exists(DECISIONS_CSV):
        return None
    d = pd.read_csv(DECISIONS_CSV)
    d = d[(d["plant_id"] == plant_id) & (d["water"].astype(str) == "True")]
    if d.empty:
        return None
    last = pd.to_datetime(d["timestamp"].iloc[-1])
    return (now - last).total_seconds() / 60


def _features_for(plant_id: str, reading: dict) -> dict:
    """Live features for the predictor, from the last two stored readings."""
    df = sensor.load_readings(READINGS_CSV)
    df = df[df["plant_id"] == plant_id].tail(13)   # ~2 h at 10-min interval
    prev = float(df["soil_moisture"].iloc[-2]) if len(df) >= 2 else reading["soil_moisture"]
    return {
        "current_moisture": reading["soil_moisture"],
        "temperature": reading["temperature"],
        "humidity": reading["humidity"],
        "light": reading["light"],
        "previous_moisture": prev,
        "moisture_change": reading["soil_moisture"] - prev,
        "watering_recently": int(df["watering"].max()) if len(df) else reading["watering"],
    }


def process_reading(reading: dict) -> dict:
    pid = reading["plant_id"]
    now = datetime.strptime(reading["timestamp"], sensor.TIME_FORMAT)
    leaf = _load_leaf_state().get(pid)
    probs = leaf["probs"] if leaf else None
    leaf_status = leaf["label"] if leaf else None

    pred = predictor.predict(_features_for(pid, reading))
    p = phi_mod.compute_phi(reading["soil_moisture"], reading["temperature"],
                            reading["humidity"], reading["light"], probs)
    strategy = STRATEGY.get(pid, "ai")
    if strategy == "threshold":
        dec = irrigation.threshold_decision(reading["soil_moisture"])
    else:
        dec = irrigation.ai_decision(reading["soil_moisture"], pred, p["phi"], leaf_status,
                                     _minutes_since_last_watering(pid, now))
    row = {"timestamp": reading["timestamp"], "plant_id": pid, "strategy": strategy,
           "soil_moisture": reading["soil_moisture"], "predicted_moisture": round(pred, 1),
           **p, "leaf_status": leaf_status, **dec,
           "water_ml": round(dec["duration_s"] * PUMP_ML_PER_S, 1)}
    _log_decision(row)
    return row


@app.post("/api/readings")
def post_reading():
    try:
        reading = sensor.validate_reading(request.get_json(force=True) or {})
    except sensor.InvalidReading as e:
        return jsonify({"ok": False, "error": str(e)}), 400
    sensor.append_reading(READINGS_CSV, reading)
    row = process_reading(reading)
    # Keep the ESP32 response tiny and flat - easy to parse with ArduinoJson.
    return jsonify({"ok": True, "pump": int(row["water"]), "duration_s": row["duration_s"],
                    "phi": row["phi"], "reason": row["reason"]})


@app.post("/api/leaf")
def post_leaf():
    pid = request.args.get("plant_id", "").strip()
    if not pid:
        return jsonify({"ok": False, "error": "plant_id query parameter required"}), 400
    img = request.files.get("image")
    data = img.read() if img else request.get_data()   # multipart OR raw JPEG (ESP32-CAM)
    if not data:
        return jsonify({"ok": False, "error": "no image received"}), 400
    try:
        result = classifier.predict(data)
    except RuntimeError as e:
        return jsonify({"ok": False, "error": str(e)}), 503
    result["timestamp"] = datetime.now().strftime(sensor.TIME_FORMAT)
    state = _load_leaf_state()
    state[pid] = result
    _save_leaf_state(state)
    return jsonify({"ok": True, **result})


@app.get("/api/history")
def history():
    pid = request.args.get("plant_id", "P01")
    hours = float(request.args.get("hours", 24))
    if not os.path.exists(DECISIONS_CSV):
        return jsonify([])
    d = pd.read_csv(DECISIONS_CSV)
    d = d[d["plant_id"] == pid]
    r = sensor.load_readings(READINGS_CSV)
    r = r[r["plant_id"] == pid][["timestamp", "temperature", "humidity", "light"]]
    r["timestamp"] = r["timestamp"].dt.strftime(sensor.TIME_FORMAT)
    d = d.merge(r, on="timestamp", how="left").drop_duplicates("timestamp", keep="last")
    ts = pd.to_datetime(d["timestamp"])
    d = d[ts >= ts.max() - pd.Timedelta(hours=hours)] if len(d) else d
    return jsonify(json.loads(d.to_json(orient="records")))


@app.get("/api/status")
def status():
    return jsonify({"moisture_model": predictor.source, "leaf_model": classifier.source,
                    "strategy": STRATEGY, "leaf_state": _load_leaf_state()})


@app.get("/")
def dashboard():
    return render_template("index.html", plants=list(STRATEGY))


if __name__ == "__main__":
    # host=0.0.0.0 so the ESP32 on the same Wi-Fi can reach your laptop.
    app.run(host="0.0.0.0", port=5000, debug=True)
