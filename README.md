# AI-Based Plant Health Monitoring & Prediction: CSE module

Software side of the MDP: data pipeline, leaf CNN, moisture predictor, Plant Health
Index, irrigation logic, Flask dashboard, ESP32 link and TinyML conversion.

```
ESP32 sensors → POST /api/readings → validate + store CSV → moisture predictor ┐
ESP32-CAM / phone → POST /api/leaf → MobileNetV2 classifier ───────────────────┼→ PHI → decision → {"pump":1,"duration_s":6} → ESP32
                                                     dashboard (Chart.js) ←── decisions.csv
```

## Quick start

```bash
pip install -r requirements.txt
python -m pytest -q                                        # 27 tests, all modules
python scripts/simulate_data.py --days 14                  # fake data while hardware is pending
python training/train_moisture_predictor.py --csv data/sensor_data/simulated.csv
python backend/app.py                                      # http://localhost:5000
python scripts/simulate_data.py --days 2 --post http://localhost:5000   # (2nd terminal) fill dashboard
python scripts/ab_simulation.py --days 21                  # closed-loop threshold vs AI
```

Leaf classifier (needs TensorFlow; use Google Colab):
```bash
python training/train_leaf_classifier.py --data data/leaf_images --epochs 15
```

## Where each guide section lives

| Guide § | File |
|---|---|
| 3 Sensor format / cleaning | `backend/sensor.py` |
| 4–7 Leaf dataset, split, CNN, metrics | `training/train_leaf_classifier.py` |
| 8 Moisture prediction | `training/train_moisture_predictor.py`, `backend/model.py` |
| 9 PHI | `backend/phi.py` (all weights/bands in `CONFIG`) |
| 10 Irrigation logic | `backend/irrigation.py` (threshold + AI) |
| 11 Module separation | `backend/` |
| 12 Dashboard | `backend/templates/index.html` |
| 13 ESP32 communication | `esp32/sensor_reading/sensor_reading.ino`, `docs/api.md` |
| 14 TinyML | end of `train_leaf_classifier.py` (float + INT8 TFLite) |
| 15 Testing | `tests/` |
| 16 A/B comparison | `STRATEGY` in `app.py`, `scripts/ab_simulation.py` |

## Design decisions to document in the report

1. **Predictor target = moisture in 6 h *if not watered*.** Windows containing a
   pump event are excluded from training, because a model can't foresee future
   watering, and "will it get too dry if I do nothing?" is what the decision
   logic needs. On simulated data this cut MAE from ~5.9 % to ~3.0 %.
2. **Chronological train/test split** for the predictor (no future leakage).
3. **Leaf split by `leaf_id`** via `data/leaf_images/metadata.csv`
   (`filename, leaf_id, plant_id, date, class`) so the same leaf never appears in both train and test.
4. **PHI bands and weights are project choices** (`phi.py` CONFIG). Soil score
   also *drops* above 75 % (waterlogging). If no leaf image exists yet, the leaf
   weight is redistributed over soil and environment.
5. **A diseased leaf alone never triggers watering** (over-watering worsens
   fungal disease); stressed + low PHI + dry-ish soil does.
6. **Safety layers:** upper moisture guard, cooldown, duration cap on the
   server, plus a hard pump cap and offline fallback on the ESP32.

## TinyML reality check

A 224×224 MobileNetV2 (α=1.0) is ~2.5 MB even in INT8, far beyond plain-ESP32
SRAM. For on-device inference use an **ESP32-S3 with PSRAM** and retrain small:
`--img 96 --alpha 0.35` (~300–500 KB INT8). Report float vs INT8 accuracy and
on-device latency. The moisture predictor (Linear Regression) is just 7
weights; it can run on the ESP32 as plain C with no TFLite at all.

## Before the physical trial: calibrate

* Soil sensor `SOIL_DRY` / `SOIL_WET` in the sketch (dry air vs cup of water)
* `PUMP_ML_PER_S` in `app.py` (run pump 10 s into a measuring cup)
* `seconds_per_pct` in `irrigation.py` and `PCT_PER_PUMP_SECOND` in `ab_simulation.py`
* Retrain the predictor on **real** data after ~1 week of logging; simulated numbers are for pipeline testing only and must not appear as results.
