"""Analytics service: dashboard numbers computed from real data and the trained models."""
import pandas as pd

from app.services.anomaly_service import run_detection
from app.services.model_registry import get_registry

DATA_SOURCE = "UCI Individual Household Electric Power Consumption (France), demo mode"
DISCLAIMER = (
    "Computed from a French household's demo data (UCI dataset). "
    "Not validated for Pakistani households."
)
WEEKEND_DEFINITION = "Weekend = Saturday and Sunday."
PEAK_HOURS = [18, 19, 20, 21, 22]
MORNING_HOURS = [6, 7, 8, 9]
NIGHT_HOURS = [0, 1, 2, 3, 4, 5]


def _num(v):
    return None if pd.isna(v) else round(float(v), 3)


def _window(series: pd.Series, days: int):
    end_date = series.index.max().normalize()
    start_date = max(end_date - pd.Timedelta(days=days - 1), series.index.min().normalize())
    return start_date, end_date, series.loc[start_date:]


def _complete_day_table(series: pd.Series) -> pd.DataFrame:
    """One row per day with 24 hourly columns; days with any missing hour are dropped."""
    d = series.to_frame("kwh")
    d["date"] = d.index.normalize()
    d["hour"] = d.index.hour
    return d.pivot_table(index="date", columns="hour", values="kwh").dropna()


def _day_segments(pivot: pd.DataFrame) -> pd.DataFrame:
    """Same day features as in training, then the saved K-Means assigns a segment."""
    if pivot.empty:
        raise ValueError("No complete days (24 hourly readings) in the requested window.")
    f = pd.DataFrame(index=pivot.index)
    f["total_kwh"] = pivot.sum(axis=1)
    f["peak_share"] = pivot[PEAK_HOURS].sum(axis=1) / f["total_kwh"]
    f["morning_share"] = pivot[MORNING_HOURS].sum(axis=1) / f["total_kwh"]
    f["night_share"] = pivot[NIGHT_HOURS].sum(axis=1) / f["total_kwh"]
    f["max_hour_kwh"] = pivot.max(axis=1)

    dc = get_registry().day_clusters
    labels = dc["kmeans"].predict(dc["scaler"].transform(f[dc["features"]]))
    f["segment"] = [dc["names"][int(label)] for label in labels]
    return f


def _hourly_profile(window: pd.Series):
    w = window.dropna().to_frame("kwh")
    w["hour"] = w.index.hour
    w["weekend"] = w.index.day_of_week >= 5
    prof = (
        w.groupby(["hour", "weekend"])["kwh"]
        .mean()
        .unstack("weekend")
        .reindex(index=range(24), columns=[False, True])
    )
    peak_hour = int(w.groupby("hour")["kwh"].mean().idxmax())
    points = [
        {"hour": h, "weekday_kwh": _num(prof.loc[h, False]), "weekend_kwh": _num(prof.loc[h, True])}
        for h in range(24)
    ]
    return points, peak_hour


def get_consumption(days: int) -> dict:
    reg = get_registry()
    start, end, window = _window(reg.demo_history, days)
    f = _day_segments(_complete_day_table(window))
    points, peak_hour = _hourly_profile(window)
    calendar_days = (end - start).days + 1

    prof = reg.cluster_config["profiles"]
    grouped = f.groupby("segment")
    segments = [
        {
            "segment": name,
            "days": int(len(g)),
            "avg_total_kwh": round(float(g["total_kwh"].mean()), 2),
            "avg_peak_share_pct": round(float(g["peak_share"].mean() * 100), 1),
            "training_avg_total_kwh": round(float(prof[name]["total_kwh"]), 2),
            "training_peak_share_pct": round(float(prof[name]["peak_share"]) * 100, 1),
            "training_night_share_pct": round(float(prof[name]["night_share"]) * 100, 1),
        }
        for name, g in grouped
    ]
    sil = reg.cluster_config["silhouette_k4"]
    return {
        "data_source": DATA_SOURCE,
        "window_start": start.date(),
        "window_end": end.date(),
        "complete_days": int(len(f)),
        "incomplete_days_excluded": int(calendar_days - len(f)),
        "daily": [
            {"date": d.date(), "total_kwh": round(float(r["total_kwh"]), 2), "segment": r["segment"]}
            for d, r in f.iterrows()
        ],
        "hourly_profile": points,
        "weekend_definition": WEEKEND_DEFINITION,
        "peak_hour": peak_hour,
        "segments": segments,
    "segmentation_note": (
            "Segments are named from cluster statistics (k=4) learned on 2006 to June 2009 data, "
            "using total daily kWh and the share of usage between 18:00 and 22:59. "
            "Days near a group boundary can get a label that does not match their total "
            "(for example, a day with a very low evening share can be labelled Low). "
            f"Cluster separation is modest (silhouette {sil}); treat segments as a rough guide."
        ),
        "disclaimer": DISCLAIMER,
    }


def get_overview(days: int = 30) -> dict:
    reg = get_registry()
    series = reg.demo_history
    start, end, window = _window(series, days)
    f = _day_segments(_complete_day_table(window))
    if len(f) < 7:
        raise ValueError("Need at least 7 complete days for an overview.")

    totals = f["total_kwh"]
    avg_daily = float(totals.mean())

    prev = series.loc[start - pd.Timedelta(days=days): start - pd.Timedelta(hours=1)]
    prev_pivot = _complete_day_table(prev) if not prev.empty else None
    prev_avg = None
    if prev_pivot is not None and len(prev_pivot) >= 7:
        prev_avg = float(prev_pivot.sum(axis=1).mean())
    change = round((avg_daily - prev_avg) / prev_avg * 100, 1) if prev_avg else None

    _, peak_hour = _hourly_profile(window)
    latest = f.index.max()
    detection = run_detection("balanced", days)

    return {
        "data_source": DATA_SOURCE,
        "window_start": start.date(),
        "window_end": end.date(),
        "complete_days": int(len(f)),
        "avg_daily_kwh": round(avg_daily, 2),
        "previous_avg_daily_kwh": round(prev_avg, 2) if prev_avg is not None else None,
        "change_pct": change,
        "highest_day": {"date": totals.idxmax().date(), "total_kwh": round(float(totals.max()), 2)},
        "lowest_day": {"date": totals.idxmin().date(), "total_kwh": round(float(totals.min()), 2)},
        "latest_day": {"date": latest.date(), "total_kwh": round(float(totals.loc[latest]), 2)},
        "latest_day_segment": f.loc[latest, "segment"],
        "segment_days": {k: int(v) for k, v in f["segment"].value_counts().items()},
        "peak_hour": peak_hour,
        "estimated_monthly_kwh": round(avg_daily * 30, 1),
        "monthly_estimate_method": (
            "Average daily usage over the complete days in this window, multiplied by 30. "
            "A rough estimate, not a billing figure."
        ),
        "anomalies": {
            "level": "balanced",
            "window_days": days,
            "count": detection["anomaly_count"],
            "spikes": detection["spike_count"],
            "drops": detection["drop_count"],
        },
        "disclaimer": DISCLAIMER,
    }