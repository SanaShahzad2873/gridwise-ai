"""Anomaly detection.

Demo data: the saved Isolation Forest (trained on French household data).
Uploaded data: an Isolation Forest fitted on the user's own earlier data, using a
baseline that follows the user's recent usage level.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from app.services.dataset_service import load_dataset
from app.services.explain import explain_anomaly
from app.services.model_registry import get_registry

MAX_ITEMS = 100
MIN_REFERENCE_DAYS = 21
MIN_SCAN_DAYS = 7
LEVEL_HOURS = 168  # recent level = average of the previous 7 days
LEVEL_MIN_HOURS = 120
LEVELS = {"low": 99, "balanced": 95, "high": 90}
UPLOAD_FEATURES = ["rel_deviation", "log_ratio", "hour"]

DEMO_METHOD = (
    "Isolation Forest trained on French household data (2006 to June 2009), compared with "
    "that data's typical usage for the same day and hour."
)
UPLOAD_METHOD = (
    "Isolation Forest fitted on your own earlier data ({ref_days} days). Each hour is compared "
    "with your usual pattern for that type of day (weekday or weekend) and hour, scaled to your "
    "average usage over the previous 7 days, so gradual rises or falls in usage (for example "
    "in summer) are not flagged by themselves."
)
DEMO_DISCLAIMER = (
    "Anomalies are hours that differ from this household's typical pattern for the same "
    "day and hour. They are not necessarily faults. The model was trained on French "
    "household data and is not validated for Pakistani households."
)
UPLOAD_DISCLAIMER = (
    "Anomalies are hours that differ from your usual pattern for the same type of day and "
    "hour, given your recent usage level. They are not necessarily faults. A sustained "
    "change in usage is flagged at first and then becomes part of your recent level. "
    "The detector has not been evaluated on labelled anomalies."
)


def _prepare(series: pd.Series) -> pd.DataFrame:
    df = series.dropna().to_frame("kwh")
    df["hour"] = df.index.hour
    df["dayofweek"] = df.index.day_of_week
    df["weekend"] = df["dayofweek"] >= 5
    return df


def _add_demo_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=["expected"]).copy()
    df["expected"] = df["expected"].clip(lower=0.001)
    df["deviation"] = df["kwh"] - df["expected"]
    df["log_ratio"] = np.log(df["kwh"].clip(lower=0.001) / df["expected"])
    return df


def _add_relative_features(df: pd.DataFrame) -> pd.DataFrame:
    """Scale-free features: expected usage = recent level x usual shape of the hour."""
    df = df.dropna(subset=["shape"]).copy()
    df["expected"] = (df["level"] * df["shape"]).clip(lower=0.001)
    df["deviation"] = df["kwh"] - df["expected"]
    df["log_ratio"] = np.log(df["kwh"].clip(lower=0.001) / df["expected"])
    df["rel_deviation"] = df["deviation"] / df["level"]
    return df


def run_detection(level: str, days: int, dataset_id: str | None = None) -> dict:
    ds = load_dataset(dataset_id)
    series = ds.series.dropna()
    end = series.index.max()

    if ds.is_demo:
        reg = get_registry()
        cfg = reg.anomaly_config
        days_scanned = days
        start = end - pd.Timedelta(days=days_scanned) + pd.Timedelta(hours=1)
        window = _prepare(series.loc[start:end])
        if window.empty:
            raise ValueError("No data available for the requested window.")
        typical = reg.typical.set_index(["dayofweek", "hour"])["expected"]
        window = _add_demo_features(window.join(typical, on=["dayofweek", "hour"]))
        scores = -reg.isolation_forest.score_samples(window[cfg["features"]])
        threshold = cfg["thresholds"][level]
        percentile = cfg["levels_percentile"][level]
        synthetic = cfg["synthetic_test"] if level == "balanced" else None
        method, disclaimer = DEMO_METHOD, DEMO_DISCLAIMER
        basis = "this day and hour"
    else:
        total_days = (end - series.index.min()).days
        days_scanned = min(days, total_days - MIN_REFERENCE_DAYS)
        if days_scanned < MIN_SCAN_DAYS:
            raise ValueError(
                "Anomaly detection on an uploaded file needs at least "
                f"{MIN_REFERENCE_DAYS + MIN_SCAN_DAYS} days of data; this file covers {total_days} days."
            )
        start = end - pd.Timedelta(days=days_scanned) + pd.Timedelta(hours=1)

        # Recent level: average of the previous 7 days (the hourly series is contiguous)
        full = ds.series
        recent_level = full.shift(1).rolling(LEVEL_HOURS, min_periods=LEVEL_MIN_HOURS).mean()
        data = _prepare(full)
        data["level"] = recent_level.reindex(data.index).clip(lower=0.001)
        data = data.dropna(subset=["level"])

        ref = data.loc[: start - pd.Timedelta(hours=1)]
        window = data.loc[start:end]
        if len(ref) < MIN_REFERENCE_DAYS * 24 * 0.5 or window.empty:
            raise ValueError("Not enough valid hourly readings before the scan window.")

        # Usual shape of each (weekday/weekend, hour), relative to the recent level
        shape = (ref["kwh"] / ref["level"]).groupby([ref["weekend"], ref["hour"]]).median()
        shape = shape.rename("shape")
        ref = _add_relative_features(ref.join(shape, on=["weekend", "hour"]))
        window = _add_relative_features(window.join(shape, on=["weekend", "hour"]))

        iso = IsolationForest(n_estimators=200, random_state=42).fit(ref[UPLOAD_FEATURES])
        ref_scores = -iso.score_samples(ref[UPLOAD_FEATURES])
        scores = -iso.score_samples(window[UPLOAD_FEATURES])
        percentile = LEVELS[level]
        threshold = float(np.percentile(ref_scores, percentile))
        synthetic = None
        method = UPLOAD_METHOD.format(ref_days=round(len(ref) / 24))
        disclaimer = UPLOAD_DISCLAIMER
        basis = "this type of day and hour (given your recent usage level)"

    window = window.assign(score=scores)
    flagged = window[window["score"] > threshold].sort_values("score", ascending=False)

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
                "explanation": explain_anomaly(ts, r["kwh"], r["expected"], int(r["dayofweek"]), basis),
            }
        )

    return {
        "level": level,
        "threshold_percentile": int(percentile),
        "data_source": ds.source,
        "dataset_id": ds.dataset_id,
        "method": method,
        "window_start": window.index.min(),
        "window_end": window.index.max(),
        "days_scanned": int(days_scanned),
        "hours_checked": int(len(window)),
        "anomaly_count": int(len(flagged)),
        "spike_count": int((flagged["deviation"] > 0).sum()),
        "drop_count": int((flagged["deviation"] <= 0).sum()),
        "anomalies": items,
        "synthetic_test": synthetic,
        "disclaimer": disclaimer,
    }