"""Closed-loop A/B simulation: threshold vs AI controller on identical virtual pots.

Each strategy actually drives its own simulated pot (same weather, same noise),
so you can tune thresholds and sanity-check the AI logic BEFORE the physical
3-4 week trial. Results here are for tuning only - the report must use the
physical trial data.

    python scripts/ab_simulation.py --days 21
"""
import argparse
import math
import os
import random
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "backend"))
import irrigation  # noqa: E402
import phi as phi_mod  # noqa: E402
from model import MoisturePredictor  # noqa: E402

PCT_PER_PUMP_SECOND = 3.0   # % moisture added per pump second - measure on your pot
ML_PER_PUMP_SECOND = 8.0


def weather(days, step_min, seed):
    rng = random.Random(seed)
    out = []
    for i in range(int(days * 24 * 60 / step_min)):
        hour = (i * step_min / 60) % 24
        hot_day = 1 + 0.25 * math.sin(i * step_min / 60 / 24 * 2 * math.pi / 5)  # 5-day cycle
        day = max(0.0, math.sin(math.pi * (hour - 6) / 12))
        temp = 24 + 7 * day * hot_day + rng.gauss(0, 0.4)
        hum = 78 - 22 * day + rng.gauss(0, 1.5)
        light = max(0.0, 900 * day * hot_day + rng.gauss(0, 25)) if day > 0 else 0.0
        out.append((i, temp, hum, light, rng.gauss(0, 0.15)))
    return out


def run(strategy, wx, step_min, predictor):
    m, prev, last_water_i, rows = 65.0, 65.0, None, []
    for i, temp, hum, light, noise in wx:
        loss = 0.05 + 0.012 * max(0, temp - 20) + 0.00025 * light + 0.004 * max(0, 70 - hum)
        m = max(5.0, m - loss * step_min / 10 + noise)
        feats = {"current_moisture": m, "temperature": temp, "humidity": hum, "light": light,
                 "previous_moisture": prev, "moisture_change": m - prev,
                 "watering_recently": int(last_water_i is not None and (i - last_water_i) * step_min <= 120)}
        p = phi_mod.compute_phi(m, temp, hum, light, None)["phi"]
        if strategy == "threshold":
            d = irrigation.threshold_decision(m)
        else:
            since = None if last_water_i is None else (i - last_water_i) * step_min
            d = irrigation.ai_decision(m, predictor.predict(feats), p, None, since)
        prev = m
        if d["water"]:
            m = min(100.0, m + d["duration_s"] * PCT_PER_PUMP_SECOND)
            last_water_i = i
        rows.append({"step": i, "moisture": m, "phi": p, "water": d["water"],
                     "water_ml": d["duration_s"] * ML_PER_PUMP_SECOND})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=float, default=21)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    step = 10
    wx = weather(a.days, step, a.seed)
    predictor = MoisturePredictor()
    print(f"moisture model: {predictor.source}\n")
    soil = phi_mod.CONFIG["soil"]
    print(f"{'strategy':10s} {'events':>7s} {'water L':>8s} {'mean PHI':>9s} "
          f"{'min %':>6s} {'% time in optimal band':>23s}")
    for s in ("threshold", "ai"):
        r = run(s, wx, step, predictor)
        in_band = r["moisture"].between(soil["opt_low"], soil["opt_high"]).mean() * 100
        print(f"{s:10s} {int(r.water.sum()):7d} {r.water_ml.sum() / 1000:8.2f} {r.phi.mean():9.1f} "
              f"{r.moisture.min():6.1f} {in_band:22.1f}%")


if __name__ == "__main__":
    main()
