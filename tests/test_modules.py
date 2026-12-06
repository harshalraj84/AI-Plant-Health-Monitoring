"""Module tests (guide section 15). Run:  python -m pytest -q"""
import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "backend"))
import irrigation  # noqa: E402
import phi  # noqa: E402
import sensor  # noqa: E402

GOOD = {"timestamp": "2026-12-01 10:00", "soil_moisture": 72.4, "temperature": 27.3,
        "humidity": 65.2, "light": 430, "watering": 0, "plant_id": "P01"}


# ---------- sensor ----------
def test_valid_reading_matches_guide_example():
    r = sensor.validate_reading(GOOD)
    assert list(r) == sensor.COLUMNS and r["soil_moisture"] == 72.4


@pytest.mark.parametrize("field,value", [("soil_moisture", 130), ("humidity", -4),
                                         ("watering", 2), ("temperature", "abc"),
                                         ("timestamp", "01/12/2026 10:00")])
def test_invalid_readings_rejected(field, value):
    with pytest.raises(sensor.InvalidReading):
        sensor.validate_reading({**GOOD, field: value})


def test_missing_field_rejected():
    bad = dict(GOOD)
    del bad["light"]
    with pytest.raises(sensor.InvalidReading, match="light"):
        sensor.validate_reading(bad)


def test_clean_fills_short_gaps_drops_long_ones_and_bad_values():
    ts = pd.date_range("2026-12-01 00:00", periods=30, freq="10min")
    df = pd.DataFrame({"timestamp": ts, "soil_moisture": 60.0, "temperature": 25.0,
                       "humidity": 60.0, "light": 100.0, "watering": 0, "plant_id": "P01"})
    df.loc[5, "soil_moisture"] = 999          # sensor glitch
    df = df.drop(index=range(15, 25))          # 100-minute outage
    out = sensor.clean_readings(df)
    assert out["soil_moisture"].max() <= 100
    assert pd.Timestamp("2026-12-01 00:50") in set(out["timestamp"])      # short gap filled
    assert pd.Timestamp("2026-12-01 03:00") not in set(out["timestamp"])  # long gap not invented


def test_features_target_is_exact_horizon():
    ts = pd.date_range("2026-12-01", periods=60, freq="10min")
    df = pd.DataFrame({"timestamp": ts, "soil_moisture": [80 - 0.2 * i for i in range(60)],
                       "temperature": 25.0, "humidity": 60.0, "light": 100.0,
                       "watering": 0, "plant_id": "P01"})
    f = sensor.build_features(df, horizon_hours=1)
    row = f.iloc[0]
    assert row["future_moisture"] == pytest.approx(row["current_moisture"] - 0.2 * 6)
    assert len(f) == 60 - 6 - 1


# ---------- PHI ----------
def test_phi_guide_example():
    assert phi.phi_from_scores(65, 80, 90) == 78.0


def test_leaf_score_guide_rule():
    # 100*0.08 + 50*0.17 + 20*0.75 = 31.5
    assert phi.leaf_score({"healthy": 0.08, "stressed": 0.17, "diseased": 0.75}) == pytest.approx(31.5)


@pytest.mark.parametrize("m,expected", [(0, 0), (20, 0), (35, 50), (50, 100), (75, 100), (100, 40)])
def test_soil_score_boundaries(m, expected):
    assert phi.soil_score(m) == pytest.approx(expected)


def test_phi_always_in_range_and_without_leaf():
    for m in range(0, 101, 5):
        for t in (5, 25, 45):
            p = phi.compute_phi(m, t, 60, 500, {"healthy": 1, "stressed": 0, "diseased": 0})
            assert 0 <= p["phi"] <= 100
    p = phi.compute_phi(60, 25, 60, 500, None)
    assert p["leaf_score"] is None and p["phi"] == 100.0


# ---------- irrigation ----------
def test_guide_example_waters():
    d = irrigation.ai_decision(38, 29, 43, "stressed", None)
    assert d["water"] and d["duration_s"] > 0


def test_wet_healthy_plant_does_not_water():
    assert not irrigation.ai_decision(72, 65, 92, "healthy", None)["water"]


def test_upper_guard_beats_everything():
    assert not irrigation.ai_decision(75, 20, 10, "stressed", None)["water"]


def test_critical_overrides_cooldown():
    assert irrigation.ai_decision(25, 20, 30, "stressed", minutes_since_last_watering=5)["water"]


def test_cooldown_blocks_predictive_watering():
    assert not irrigation.ai_decision(50, 40, 70, "healthy", minutes_since_last_watering=10)["water"]


def test_predictive_waters_before_threshold_would():
    # 48% now, but heading to 40% - AI waters, threshold (40%) does not.
    assert irrigation.ai_decision(48, 40, 75, "healthy", None)["water"]
    assert not irrigation.threshold_decision(48)["water"]


def test_diseased_leaf_alone_is_not_a_reason_to_water():
    assert not irrigation.ai_decision(55, 50, 40, "diseased", None)["water"]


def test_duration_is_capped():
    d = irrigation.ai_decision(0, 0, 0, "stressed", None)
    assert d["duration_s"] <= irrigation.CONFIG["ai"]["max_duration_s"]
