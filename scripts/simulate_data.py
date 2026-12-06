"""Generate realistic-looking fake sensor data in the project CSV format.

Use it to build and test the whole software pipeline BEFORE the hardware is
ready. Never report results from simulated data as experimental results.

    python scripts/simulate_data.py --days 14 --out data/sensor_data/simulated.csv
    python scripts/simulate_data.py --days 2 --post http://localhost:5000   # replay into backend
"""
import argparse
import csv
import json
import math
import random
import sys
import urllib.request
from datetime import datetime, timedelta

COLUMNS = ["timestamp", "soil_moisture", "temperature", "humidity", "light", "watering", "plant_id"]


def simulate(days, plant_id="P01", start=None, step_min=10, threshold=40.0, seed=0):
    rng = random.Random(seed)
    t = start or datetime(2026, 12, 1, 0, 0)
    moisture = 70.0
    rows = []
    for _ in range(int(days * 24 * 60 / step_min)):
        hour = t.hour + t.minute / 60
        day = max(0.0, math.sin(math.pi * (hour - 6) / 12))           # 0 at night, 1 at noon
        temp = 24 + 7 * day + rng.gauss(0, 0.4)
        hum = 78 - 22 * day + rng.gauss(0, 1.5)
        light = max(0.0, 900 * day + rng.gauss(0, 25)) if day > 0 else rng.uniform(0, 5)
        # Evapotranspiration: faster when hot, bright and dry.
        loss = 0.05 + 0.012 * max(0, temp - 20) + 0.00025 * light + 0.004 * max(0, 70 - hum)
        moisture -= loss * step_min / 10 + rng.gauss(0, 0.15)
        watering = 0
        if moisture < threshold:            # simple threshold controller for the sim
            watering = 1
            moisture += rng.uniform(22, 28)
        moisture = min(95.0, max(5.0, moisture))
        rows.append([t.strftime("%Y-%m-%d %H:%M"), round(moisture, 1), round(temp, 1),
                     round(hum, 1), round(light, 0), watering, plant_id])
        t += timedelta(minutes=step_min)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=float, default=14)
    ap.add_argument("--plants", default="P01,P02")
    ap.add_argument("--out", default="data/sensor_data/simulated.csv")
    ap.add_argument("--post", help="backend base URL; replays readings instead of writing CSV")
    a = ap.parse_args()

    rows = []
    for i, pid in enumerate(a.plants.split(",")):
        rows += simulate(a.days, pid, seed=i)
    rows.sort(key=lambda r: r[0])

    if a.post:
        for r in rows:
            body = json.dumps(dict(zip(COLUMNS, r))).encode()
            req = urllib.request.Request(a.post.rstrip("/") + "/api/readings", body,
                                         {"Content-Type": "application/json"})
            urllib.request.urlopen(req).read()
        print(f"posted {len(rows)} readings to {a.post}")
        return
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {a.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
