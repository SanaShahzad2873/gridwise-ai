"""Anomaly detection service using the trained Isolation Forest."""
import numpy as np
import pandas as pd

from app.services.explain import explain_anomaly
from app.services.model_registry import get_registry

DATA_SOURCE = "UCI Individual Household Electric Power Consumption (France), demo mode"
MAX_ITEMS = 100
DISCLAIMER = (
    "Anomalies are hours that differ from this household's typical pattern for the same "
    "day and hour. They are not necessarily faults. The model was trained on French "
    "household data and is not validated for Pakistani households."
)


def run_detection(level: str, days: int) -> dict:
    reg = get_registry()
    cfg = reg.anomaly_config
    threshold = cfg["thresholds"][level]

    series = reg.demo_history.dropna()
    end = series.index.max()
    start = end - pd.Timedelta(days=days) + pd.Timedelta(hours=1)
    window = series.loc[start:end]
    if window.empty:
        raise ValueError("No data available for the requested window.")

    typical = reg.typical.set_index(["dayofweek", "hour"])["expected"]
    df = window.to_frame("kwh")
    df["hour"] = df.index.hour
    df["dayofweek"] = df.index.day_of_week
    df = df.join(typical, on=["dayofweek", "hour"])

    df["deviation"] = df["kwh"] - df["expected"]
    df["log_ratio"] = np.log(df["kwh"].clip(lower=0.001) / df["expected"])
    df["score"] = -reg.isolation_forest.score_samples(df[cfg["features"]])

    flagged = df[df["score"] > threshold].sort_values("score", ascending=False)

    items = []
    for ts, r in flagged.head(MAX_ITEMS).iterrows():
        is_spike = r["deviation"] > 0
        factor = r["kwh"] / r["expected"] if is_spike else r["expected"] / max(r["kwh"], 0.001)
        items.append(
            {
                "timestamp": ts,
                "kwh": round(float(r["kwh"]), 3),
                "expected_kwh": round(float(r["expected"]), 3),
                "deviation_kwh": round(float(r["deviation"]), 3),
                "type": "spike" if is_spike else "drop",
                "times_vs_typical": round(float(factor), 1),
                "score": round(float(r["score"]), 3),
                "explanation": explain_anomaly(ts, r["kwh"], r["expected"], int(r["dayofweek"])),
            }
        )

    return {
        "level": level,
        "threshold_percentile": cfg["levels_percentile"][level],
        "data_source": DATA_SOURCE,
        "window_start": window.index.min(),
        "window_end": window.index.max(),
        "hours_checked": int(len(df)),
        "anomaly_count": int(len(flagged)),
        "spike_count": int((flagged["deviation"] > 0).sum()),
        "drop_count": int((flagged["deviation"] <= 0).sum()),
        "anomalies": items,
        # Measured only at the "balanced" level, on synthetic (injected) anomalies
        "synthetic_test": cfg["synthetic_test"] if level == "balanced" else None,
        "disclaimer": DISCLAIMER,
    }