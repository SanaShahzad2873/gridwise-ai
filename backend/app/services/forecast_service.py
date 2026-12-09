"""Forecasting service: recursive hour-by-hour forecast using the trained XGBoost model."""
import numpy as np
import pandas as pd

from app.services.explain import explain_forecast
from app.services.model_registry import get_registry

STEPS = {"24h": 24, "7d": 168}
HISTORY_HOURS = 168
DATA_SOURCE = "UCI Individual Household Electric Power Consumption (France), demo mode"
DISCLAIMER = (
    "Demo forecast based on a French household's data (UCI dataset). "
    "The model is not validated for Pakistani households."
)


def _usable_history(series: pd.Series) -> pd.Series:
    """Cut the series at the latest hour that has 168 complete hours before it."""
    complete = series.notna().rolling(HISTORY_HOURS).sum().eq(HISTORY_HOURS)
    if not complete.any():
        raise ValueError("Not enough complete history (need 168 consecutive hours).")
    return series.loc[: complete[complete].index.max()]


def _make_row(hist: pd.Series, ts: pd.Timestamp) -> dict:
    """Features for one hour, using only data before that hour (same as training)."""
    return {
        "hour": ts.hour,
        "dayofweek": ts.day_of_week,
        "month": ts.month,
        "is_weekend": int(ts.day_of_week >= 5),
        "lag_1": hist.iloc[-1],
        "lag_24": hist.iloc[-24],
        "lag_168": hist.iloc[-168],
        "roll_mean_24": hist.iloc[-24:].mean(),
        "roll_std_24": hist.iloc[-24:].std(),
        "roll_mean_168": hist.iloc[-168:].mean(),
    }


def _recursive_forecast(history: pd.Series, model, features: list, steps: int) -> pd.Series:
    hist = history.iloc[-HISTORY_HOURS:].copy()
    out = {}
    for _ in range(steps):
        ts = hist.index[-1] + pd.Timedelta(hours=1)
        row = pd.DataFrame([_make_row(hist, ts)])[features]
        yhat = max(float(model.predict(row)[0]), 0.0)  # usage cannot be negative
        hist.loc[ts] = yhat
        out[ts] = yhat
    return pd.Series(out)


def run_forecast(horizon: str) -> dict:
    reg = get_registry()
    steps = STEPS[horizon]

    history = _usable_history(reg.demo_history)
    preds = _recursive_forecast(history, reg.forecaster, reg.features, steps)

    # SHAP explanation for the first forecast hour (its lag features are real data)
    first_ts = preds.index[0]
    row = pd.DataFrame([_make_row(history.iloc[-HISTORY_HOURS:], first_ts)])[reg.features]
    shap_row = reg.explainer.shap_values(row)[0]
    explanation = explain_forecast(
        feature_values=row.iloc[0].to_dict(),
        shap_values=dict(zip(reg.features, map(float, shap_row))),
        base_value=float(np.ravel(reg.explainer.expected_value)[0]),
        timestamp=first_ts,
    )

    total = float(preds.sum())
    peak_ts = preds.idxmax()
    backtest = reg.forecast_meta["recursive_backtest_2010"][horizon]

    return {
        "horizon": horizon,
        "mode": "demo",
        "data_source": DATA_SOURCE,
        "history_end": history.index[-1],
        "points": [{"timestamp": t, "kwh": round(float(v), 3)} for t, v in preds.items()],
        "total_kwh": round(total, 3),
        "peak": {"timestamp": peak_ts, "kwh": round(float(preds.loc[peak_ts]), 3)},
        "estimated_monthly_kwh": round(total / (steps / 24) * 30, 1),
        "monthly_estimate_method": (
            "Average daily usage in this forecast multiplied by 30. "
            "A rough estimate, not a billing figure."
        ),
        "expected_error": backtest,
        "explanation": {
            "explained_timestamp": first_ts,
            "summary": explanation["summary"],
            "drivers": explanation["drivers"],
            "other_kwh": explanation["other_kwh"],
            "note": explanation["note"],
        },
        "disclaimer": DISCLAIMER,
    }