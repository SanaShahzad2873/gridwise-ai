"""Turn SHAP values into a plain-language explanation of a forecast.

Only facts that are present in the inputs are reported (feature values and
their SHAP contributions). No causes are invented.
"""
from __future__ import annotations

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTHS = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]

LABELS = {
    "hour": lambda v: f"the time of day ({int(v):02d}:00)",
    "dayofweek": lambda v: f"the day of the week ({DAYS[int(v)]})",
    "month": lambda v: f"the month ({MONTHS[int(v) - 1]})",
    "is_weekend": lambda v: "it being a weekend" if v else "it being a weekday",
    "lag_1": lambda v: f"usage in the previous hour ({v:.2f} kWh)",
    "lag_24": lambda v: f"usage at this hour yesterday ({v:.2f} kWh)",
    "lag_168": lambda v: f"usage at this hour last week ({v:.2f} kWh)",
    "roll_mean_24": lambda v: f"the average of the last 24 hours ({v:.2f} kWh)",
    "roll_std_24": lambda v: f"how much usage varied over the last 24 hours ({v:.2f})",
    "roll_mean_168": lambda v: f"the average of the last 7 days ({v:.2f} kWh)",
}

NOTE = (
    "This explains what the model relied on for this estimate. It does not prove "
    "what caused the usage. The model was trained on French household data and is "
    "not validated for Pakistani households."
)


def _label(feature: str, value: float) -> str:
    fn = LABELS.get(feature)
    return fn(value) if fn else f"{feature} ({value})"


def explain_forecast(
    feature_values: dict,
    shap_values: dict,
    base_value: float,
    timestamp=None,
    top_n: int = 3,
    min_effect: float = 0.01,
) -> dict:
    """Return a dict with a readable summary and the structured drivers."""
    contributions = {f: float(shap_values[f]) for f in shap_values}
    prediction = float(base_value) + sum(contributions.values())

    ranked = sorted(contributions.items(), key=lambda kv: abs(kv[1]), reverse=True)
    top = [(f, c) for f, c in ranked if abs(c) >= min_effect][:top_n]
    top_features = {f for f, _ in top}
    other = sum(c for f, c in contributions.items() if f not in top_features)

    drivers = [
        {
            "feature": f,
            "description": _label(f, feature_values[f]),
            "effect_kwh": round(c, 3),
            "direction": "raised" if c > 0 else "lowered",
        }
        for f, c in top
    ]

    when = f" for {timestamp:%d %b %Y, %H:%M}" if timestamp is not None else ""
    parts = [
        f"The model estimates {prediction:.2f} kWh{when}. "
        f"Its typical estimate is {base_value:.2f} kWh."
    ]
    if drivers:
        reasons = "; ".join(
            f"{d['description']} {d['direction']} the estimate by {abs(d['effect_kwh']):.2f} kWh"
            for d in drivers
        )
        parts.append(f"Main reasons: {reasons}.")
    if abs(other) >= min_effect:
        verb = "raised" if other > 0 else "lowered"
        parts.append(f"All other factors together {verb} it by {abs(other):.2f} kWh.")

    return {
        "prediction_kwh": round(prediction, 3),
        "base_kwh": round(float(base_value), 3),
        "drivers": drivers,
        "other_kwh": round(other, 3),
        "summary": " ".join(parts),
        "note": NOTE,
    }
def explain_anomaly(timestamp, kwh: float, expected: float, dayofweek: int,
                    basis: str = "this day and hour") -> str:
    """Plain-language description of an unusual hour (only facts from the data)."""
    if kwh >= expected:
        factor, word = kwh / expected, "higher"
    else:
        factor, word = expected / max(kwh, 0.001), "lower"
    return (
        f"{timestamp:%d %b %Y, %H:%M} ({DAYS[int(dayofweek)]}): usage was {kwh:.2f} kWh, "
        f"while {basis} typically see {expected:.2f} kWh. "
        f"That is about {factor:.1f}x {word} than typical."
    )