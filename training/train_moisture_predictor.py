"""Module 4 - train and compare soil-moisture predictors.

    python training/train_moisture_predictor.py --csv data/sensor_data/readings.csv

Compares a naive baseline, Linear Regression and Random Forest on MAE / RMSE / R2
using a CHRONOLOGICAL split (train on the past, test on the future - a random
split leaks neighbouring time steps and inflates scores). Saves the chosen model
to models/moisture_predictor/model.joblib and an actual-vs-predicted plot to results/.
"""
import argparse
import json
import os
import sys

import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "backend"))
import sensor  # noqa: E402


def metrics(y, p):
    return {"MAE": round(mean_absolute_error(y, p), 3),
            "RMSE": round(float(np.sqrt(mean_squared_error(y, p))), 3),
            "R2": round(r2_score(y, p), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=os.path.join(ROOT, "data/sensor_data/readings.csv"))
    ap.add_argument("--horizon", type=float, default=6, help="hours ahead")
    ap.add_argument("--test-frac", type=float, default=0.2)
    a = ap.parse_args()

    df = sensor.clean_readings(sensor.load_readings(a.csv))
    data = sensor.build_features(df, horizon_hours=a.horizon).sort_values("timestamp")
    if len(data) < 100:
        sys.exit(f"only {len(data)} usable rows - collect more data first")
    cut = data["timestamp"].iloc[int(len(data) * (1 - a.test_frac))]
    train, test = data[data["timestamp"] < cut], data[data["timestamp"] >= cut]
    X_tr, y_tr = train[sensor.FEATURES].values, train["future_moisture"].values
    X_te, y_te = test[sensor.FEATURES].values, test["future_moisture"].values
    print(f"train {len(train)} rows | test {len(test)} rows | split at {cut}")

    results = {"Naive (future = current)": metrics(y_te, test["current_moisture"].values)}
    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=200, min_samples_leaf=5,
                                               random_state=42, n_jobs=-1),
    }
    preds = {}
    for name, m in models.items():
        m.fit(X_tr, y_tr)
        preds[name] = m.predict(X_te)
        results[name] = metrics(y_te, preds[name])

    print(f"\n{'Model':28s} {'MAE':>7s} {'RMSE':>7s} {'R2':>7s}")
    for name, r in results.items():
        print(f"{name:28s} {r['MAE']:7.3f} {r['RMSE']:7.3f} {r['R2']:7.3f}")

    # "Simplest model that performs adequately": keep LR unless RF is clearly better.
    lr, rf = results["Linear Regression"]["MAE"], results["Random Forest"]["MAE"]
    best = "Random Forest" if rf < 0.85 * lr else "Linear Regression"
    print(f"\nchosen: {best}")

    out_dir = os.path.join(ROOT, "models", "moisture_predictor")
    os.makedirs(out_dir, exist_ok=True)
    joblib.dump({"model": models[best], "features": sensor.FEATURES, "name": best,
                 "horizon_hours": a.horizon}, os.path.join(out_dir, "model.joblib"))
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "moisture_metrics.json"), "w") as f:
        json.dump({"chosen": best, "results": results, "horizon_hours": a.horizon}, f, indent=2)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        sub = test.assign(pred=preds[best])
        pid = sub["plant_id"].iloc[0]
        sub = sub[sub["plant_id"] == pid]
        fig, ax = plt.subplots(figsize=(10, 4))
        target_time = sub["timestamp"] + np.timedelta64(int(a.horizon * 60), "m")
        ax.plot(target_time, sub["future_moisture"], label="Actual")
        ax.plot(target_time, sub["pred"], "--", label=f"Predicted ({best})")
        ax.set(xlabel="Time", ylabel="Soil moisture (%)",
               title=f"Actual vs predicted soil moisture, {a.horizon:g} h ahead ({pid})")
        ax.legend()
        fig.autofmt_xdate()
        fig.tight_layout()
        fig.savefig(os.path.join(ROOT, "results", "moisture_actual_vs_pred.png"), dpi=150)
        print("saved results/moisture_actual_vs_pred.png")
    except ImportError:
        print("matplotlib not installed - skipping plot")


if __name__ == "__main__":
    main()
