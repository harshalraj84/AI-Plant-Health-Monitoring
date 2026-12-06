# ESP32 ↔ Backend contract

Everything is local time (IST), `YYYY-MM-DD HH:MM`. One reading every **10 minutes** per plant.

## `POST /api/readings`  (ESP32 → backend)

```json
{"timestamp": "2026-12-01 10:00", "soil_moisture": 72.4, "temperature": 27.3,
 "humidity": 65.2, "light": 430, "watering": 0, "plant_id": "P01"}
```

| field | unit | valid range | notes |
|---|---|---|---|
| timestamp | – | – | may be `""` → server time is used |
| soil_moisture | % | 0–100 | calibrated (0 = dry air, 100 = in water) |
| temperature | °C | 0–60 | |
| humidity | % RH | 0–100 | |
| light | lux | 0–120000 | |
| watering | 0/1 | – | 1 if the pump ran since the previous reading |
| plant_id | – | non-empty | `P01` = AI pot, `P02` = threshold pot |

**Response 200**: `{"ok": true, "pump": 1, "duration_s": 6, "phi": 43.0, "reason": "..."}`
**Response 400**: `{"ok": false, "error": "soil_moisture=130.0 outside valid range [0.0, 100.0]"}`

The ESP32 also has a hard pump cap (15 s) and a local fallback (water 5 s if soil < 30 %) when the server can't be reached.

## `POST /api/leaf?plant_id=P01`  (ESP32-CAM or phone → backend)

Body: raw JPEG bytes, or multipart form with field `image`.
Response: `{"ok": true, "label": "diseased", "confidence": 0.75, "probs": {"healthy": 0.08, "stressed": 0.17, "diseased": 0.75}}`
The latest result per plant is used for PHI until a new image arrives.

## `GET /api/history?plant_id=P01&hours=24`, `GET /api/status`

Used by the dashboard. History rows = decision log joined with sensor readings.

## Files written

* `data/sensor_data/readings.csv`: raw validated readings (guide format)
* `data/sensor_data/decisions.csv`: every decision with predicted moisture, PHI components, water used, and reason. **This file is your experiment log.**
