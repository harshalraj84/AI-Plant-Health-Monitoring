"""Module 5 - Plant Health Index (0-100).

PHI = w_soil * Soil Score + w_env * Environment Score + w_leaf * Leaf Score

IMPORTANT: every number in CONFIG is a project design choice (a starting point
for chilli / Capsicum annuum in pots), NOT an established scientific constant.
Tune them from your own trial data and cite literature for the bands in the
report. Keep all tunables here so the report and the code never disagree.
"""
from __future__ import annotations

CONFIG = {
    "weights": {"soil": 0.40, "env": 0.20, "leaf": 0.40},
    # Soil moisture (%): trapezoid. 0 at/below dry_limit, 100 inside optimal band,
    # falls back to wet_floor_score at 100% (waterlogging is also stress).
    "soil": {"dry_limit": 20.0, "opt_low": 50.0, "opt_high": 75.0, "wet_floor_score": 40.0},
    # Environment: each factor scored 0-100 with a trapezoid, then averaged.
    "env": {
        "temperature": {"zero_low": 10.0, "opt_low": 20.0, "opt_high": 30.0, "zero_high": 40.0},
        "humidity": {"zero_low": 20.0, "opt_low": 50.0, "opt_high": 80.0, "zero_high": 100.0},
        "light": {"zero_low": 0.0, "opt_low": 300.0, "opt_high": 20000.0, "zero_high": 100000.0},
        "factor_weights": {"temperature": 0.4, "humidity": 0.3, "light": 0.3},
    },
    # Leaf score from classifier probabilities (guide's starting rule).
    "leaf": {"healthy": 100.0, "stressed": 50.0, "diseased": 20.0},
}


def _clamp(x: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, x))


def trapezoid(x: float, zero_low: float, opt_low: float, opt_high: float, zero_high: float) -> float:
    """100 inside [opt_low, opt_high], linear down to 0 at zero_low / zero_high."""
    if opt_low <= x <= opt_high:
        return 100.0
    if x < opt_low:
        return 0.0 if x <= zero_low else 100.0 * (x - zero_low) / (opt_low - zero_low)
    return 0.0 if x >= zero_high else 100.0 * (zero_high - x) / (zero_high - opt_high)


def soil_score(moisture: float, cfg: dict = CONFIG["soil"]) -> float:
    m = _clamp(moisture)
    if m <= cfg["dry_limit"]:
        return 0.0
    if m < cfg["opt_low"]:
        return 100.0 * (m - cfg["dry_limit"]) / (cfg["opt_low"] - cfg["dry_limit"])
    if m <= cfg["opt_high"]:
        return 100.0
    # Over-wet: linear from 100 down to wet_floor_score at 100% moisture.
    frac = (m - cfg["opt_high"]) / (100.0 - cfg["opt_high"])
    return 100.0 - frac * (100.0 - cfg["wet_floor_score"])


def environment_score(temperature: float, humidity: float, light: float,
                      cfg: dict = CONFIG["env"]) -> float:
    fw = cfg["factor_weights"]
    scores = {
        "temperature": trapezoid(temperature, **cfg["temperature"]),
        "humidity": trapezoid(humidity, **cfg["humidity"]),
        "light": trapezoid(light, **cfg["light"]),
    }
    return sum(fw[k] * scores[k] for k in scores) / sum(fw.values())


def leaf_score(probs: dict, cfg: dict = CONFIG["leaf"]) -> float:
    """probs: {"healthy": p, "stressed": p, "diseased": p}. Renormalised so small
    rounding errors from the model don't matter."""
    total = sum(probs.get(k, 0.0) for k in cfg)
    if total <= 0:
        raise ValueError("leaf probabilities must sum to > 0")
    return sum(cfg[k] * probs.get(k, 0.0) for k in cfg) / total


def compute_phi(moisture: float, temperature: float, humidity: float, light: float,
                leaf_probs: dict | None, config: dict = CONFIG) -> dict:
    """Return PHI plus its components (log the components - you'll need them
    to justify the weights in the report). If no leaf image is available yet,
    the leaf weight is redistributed over soil and environment."""
    w = dict(config["weights"])
    s = soil_score(moisture, config["soil"])
    e = environment_score(temperature, humidity, light, config["env"])
    l = leaf_score(leaf_probs, config["leaf"]) if leaf_probs else None
    if l is None:
        total = w["soil"] + w["env"]
        phi = (w["soil"] * s + w["env"] * e) / total
    else:
        phi = (w["soil"] * s + w["env"] * e + w["leaf"] * l) / sum(w.values())
    return {"phi": round(_clamp(phi), 1), "soil_score": round(s, 1),
            "env_score": round(e, 1), "leaf_score": None if l is None else round(l, 1)}


def phi_from_scores(soil: float, env: float, leaf: float, weights: dict = CONFIG["weights"]) -> float:
    return round((weights["soil"] * soil + weights["env"] * env + weights["leaf"] * leaf)
                 / sum(weights.values()), 1)
