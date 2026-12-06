"""Module 6 - irrigation decision logic (pure functions, no hardware code).

Two strategies so the A/B experiment runs identical code paths:
    threshold_decision()  - conventional baseline
    ai_decision()         - sensors + leaf health + predicted moisture + PHI

Both return a dict: {"water": bool, "duration_s": int, "reason": str}
All thresholds are project design choices - tune them during the trial.
"""
from __future__ import annotations

CONFIG = {
    "threshold": {"on_below": 40.0, "duration_s": 5},
    "ai": {
        "critical_low": 30.0,        # water immediately below this, no matter what
        "target_low": 45.0,          # don't let predicted moisture fall below this
        "upper_guard": 70.0,         # never water above this (root rot / disease risk)
        "low_phi": 50.0,             # plant looks unhealthy
        "cooldown_min": 60,          # min minutes between pump events
        "base_duration_s": 3,
        "max_duration_s": 10,
        "seconds_per_pct": 0.4,      # pump seconds per % moisture deficit - CALIBRATE
    },
}


def threshold_decision(current_moisture: float, cfg: dict = CONFIG["threshold"]) -> dict:
    if current_moisture < cfg["on_below"]:
        return {"water": True, "duration_s": cfg["duration_s"],
                "reason": f"moisture {current_moisture:.1f}% < threshold {cfg['on_below']}%"}
    return {"water": False, "duration_s": 0, "reason": "moisture above threshold"}


def _duration(deficit: float, cfg: dict) -> int:
    d = cfg["base_duration_s"] + cfg["seconds_per_pct"] * max(0.0, deficit)
    return int(round(min(cfg["max_duration_s"], d)))


def ai_decision(current_moisture: float, predicted_moisture: float | None, phi: float,
                leaf_status: str | None, minutes_since_last_watering: float | None,
                cfg: dict = CONFIG["ai"]) -> dict:
    """Rules are evaluated in priority order; the first match wins, and the
    reason string is what you show on the dashboard and log for the report."""
    pred = predicted_moisture if predicted_moisture is not None else current_moisture
    no = lambda r: {"water": False, "duration_s": 0, "reason": r}

    # 1. Safety guards
    if current_moisture >= cfg["upper_guard"]:
        return no(f"soil already wet ({current_moisture:.1f}%)")
    in_cooldown = (minutes_since_last_watering is not None
                   and minutes_since_last_watering < cfg["cooldown_min"])

    # 2. Emergency: overrides cooldown
    if current_moisture < cfg["critical_low"]:
        return {"water": True, "duration_s": _duration(cfg["target_low"] - current_moisture, cfg),
                "reason": f"critical: moisture {current_moisture:.1f}% < {cfg['critical_low']}%"}
    if in_cooldown:
        return no(f"cooldown ({minutes_since_last_watering:.0f} min since last watering)")

    # 3. Predictive: water now if moisture is heading below target
    if pred < cfg["target_low"]:
        return {"water": True, "duration_s": _duration(cfg["target_low"] - pred, cfg),
                "reason": f"predicted moisture {pred:.1f}% < target {cfg['target_low']}%"}

    # 4. Health-driven: stressed + low PHI + soil not comfortably moist
    #    (a diseased leaf is NOT treated as a reason to water - over-watering
    #    often makes fungal disease worse)
    if leaf_status == "stressed" and phi < cfg["low_phi"] and current_moisture < cfg["target_low"] + 10:
        return {"water": True, "duration_s": cfg["base_duration_s"],
                "reason": f"leaf stressed, PHI {phi:.0f} < {cfg['low_phi']:.0f}, soil on dry side"}

    return no("moisture adequate now and over the prediction horizon")
