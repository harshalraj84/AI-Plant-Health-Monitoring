"""Backend integration test: POST readings like the ESP32 would."""
import importlib
import os
import sys

BACKEND = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "backend")
sys.path.insert(0, BACKEND)


def test_reading_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setenv("READINGS_CSV", str(tmp_path / "r.csv"))
    monkeypatch.setenv("DECISIONS_CSV", str(tmp_path / "d.csv"))
    import app as app_mod
    app_mod = importlib.reload(app_mod)
    monkeypatch.setattr(app_mod, "LEAF_STATE", str(tmp_path / "leaf.json"))
    c = app_mod.app.test_client()

    r = c.post("/api/readings", json={"timestamp": "2026-12-01 10:00", "soil_moisture": 72.4,
                                      "temperature": 27.3, "humidity": 65.2, "light": 430,
                                      "watering": 0, "plant_id": "P01"})
    assert r.status_code == 200 and r.json["pump"] == 0

    r = c.post("/api/readings", json={"timestamp": "2026-12-01 10:10", "soil_moisture": 25,
                                      "temperature": 31, "humidity": 50, "light": 800,
                                      "watering": 0, "plant_id": "P01"})
    assert r.json["pump"] == 1 and "critical" in r.json["reason"]

    assert c.post("/api/readings", json={"soil_moisture": 500}).status_code == 400
    hist = c.get("/api/history?plant_id=P01").json
    assert len(hist) == 2 and hist[-1]["temperature"] == 31
    assert c.get("/").status_code == 200
