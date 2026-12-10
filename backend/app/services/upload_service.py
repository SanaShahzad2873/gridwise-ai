"""CSV upload: detect columns, convert to clean hourly kWh, report data quality."""
import csv
import io
import re
import uuid
from pathlib import Path

import pandas as pd

from app.core.config import DATA_DIR

UPLOAD_DIR = DATA_DIR / "uploads"
MAX_BYTES = 10 * 1024 * 1024
MIN_DAYS = 14
MIN_COMPLETENESS = 0.70
MAX_SHORT_GAP = 3  # hours; same rule as the data preparation notebook

STRONG_TIME_HINTS = ["datetime", "timestamp", "date_time", "date time"]
VALUE_HINTS = ["kwh", "energy", "consumption", "usage", "units", "value", "reading"]

NOTE = (
    "Your file is cleaned to hourly kWh and stored locally by this app. "
    "Forecasts and analytics on uploaded data use your own history; the demo "
    "model was trained on French household data."
)


class UploadError(ValueError):
    """A problem with the uploaded file that the user can fix."""


def dataset_path(dataset_id: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{32}", dataset_id):
        raise UploadError("Invalid dataset id.")
    return UPLOAD_DIR / f"{dataset_id}.csv"


def _decode(raw: bytes) -> str:
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("latin-1")


def _read_table(raw: bytes) -> pd.DataFrame:
    try:
        df = pd.read_csv(io.StringIO(_decode(raw)), sep=None, engine="python")
    except (pd.errors.ParserError, pd.errors.EmptyDataError, csv.Error) as exc:
        raise UploadError(f"Could not read this file as a CSV table: {exc}")
    df.columns = [str(c).strip() for c in df.columns]
    if df.shape[1] < 2:
        raise UploadError("The file needs at least two columns: a timestamp and a consumption value.")
    return df


def _find_column(columns, hints):
    lower = {c.lower(): c for c in columns}
    for h in hints:
        if h in lower:
            return lower[h]
    for h in hints:
        for low, original in lower.items():
            if h in low:
                return original
    return None


def _timestamp_source(df, explicit):
    cols = list(df.columns)
    lower = {c.lower(): c for c in cols}
    if explicit:
        if explicit not in cols:
            raise UploadError(f"Timestamp column '{explicit}' not found. Columns: {cols}")
        return df[explicit].astype(str), explicit, [explicit]
    col = _find_column(cols, STRONG_TIME_HINTS)
    if col:
        return df[col].astype(str), col, [col]
    if "date" in lower and "time" in lower:
        d, t = lower["date"], lower["time"]
        combined = df[d].astype(str).str.strip() + " " + df[t].astype(str).str.strip()
        return combined, f"{d} + {t}", [d, t]
    col = _find_column(cols, ["date", "time"]) or cols[0]
    return df[col].astype(str), col, [col]


def _value_source(df, explicit, exclude):
    cols = [c for c in df.columns if c not in exclude]
    if explicit:
        if explicit not in df.columns:
            raise UploadError(f"Value column '{explicit}' not found. Columns: {list(df.columns)}")
        chosen = explicit
    else:
        chosen = _find_column(cols, VALUE_HINTS)
        if chosen is None:
            for c in cols:
                if pd.to_numeric(df[c], errors="coerce").notna().mean() > 0.8:
                    chosen = c
                    break
    if chosen is None:
        raise UploadError(f"Could not find a numeric consumption column. Columns: {list(df.columns)}")
    numeric = pd.to_numeric(df[chosen], errors="coerce")
    if numeric.notna().mean() < 0.5:
        raise UploadError(f"Column '{chosen}' does not look numeric.")
    return numeric, chosen


def _parse_timestamps(raw: pd.Series, day_first: bool) -> pd.Series:
    ts = pd.to_datetime(raw, errors="coerce", dayfirst=day_first)
    if getattr(ts.dt, "tz", None) is not None:
        ts = ts.dt.tz_convert("Asia/Karachi").dt.tz_localize(None)
    return ts


def process_upload(raw, filename, unit, day_first, ts_column, value_column) -> dict:
    df = _read_table(raw)
    raw_ts, ts_label, used = _timestamp_source(df, ts_column)
    values, value_label = _value_source(df, value_column, used)
    ts = _parse_timestamps(raw_ts, day_first)

    bad_ts = int(ts.isna().sum())
    if bad_ts / len(df) > 0.2:
        raise UploadError(
            f"More than 20% of '{ts_label}' could not be read as dates. "
            "Check the date format (try the day_first option) or choose the timestamp column."
        )
    bad_values = int((df[value_label].notna() & values.isna()).sum())

    s = pd.Series(values.to_numpy(), index=ts)
    s = s[s.index.notna()]
    duplicates = int(s.index.duplicated().sum())
    s = s[~s.index.duplicated(keep="first")].sort_index()
    negatives = int((s < 0).sum())
    s = s.mask(s < 0)  # energy cannot be negative; treated as missing

    if len(s) < 3:
        raise UploadError("Not enough readings in the file.")
    interval = s.index.to_series().diff().dropna().median()
    if interval > pd.Timedelta(minutes=61):
        raise UploadError(
            f"Readings are about {interval.total_seconds() / 3600:.1f} hours apart. "
            "This version needs hourly or finer readings."
        )
    minutes = max(1, round(interval.total_seconds() / 60))
    expected = max(1, round(60 / minutes))

    # To hourly: kWh readings are added up, kW (average power) readings are averaged.
    grouped = s.resample("h")
    counts = grouped.count()
    hourly = grouped.mean() if unit == "kw" else grouped.sum(min_count=1)
    hourly = hourly.where(counts >= expected)  # incomplete hours count as missing

    first, last = hourly.first_valid_index(), hourly.last_valid_index()
    if first is None:
        raise UploadError("No valid readings found.")
    hourly = hourly.loc[first:last]

    missing = hourly.isna()
    run_id = (missing != missing.shift()).cumsum()
    gap_len = missing.groupby(run_id).transform("sum")
    short = missing & (gap_len <= MAX_SHORT_GAP)
    filled = hourly.interpolate(method="time", limit_area="inside")
    clean = hourly.where(~short, filled)
    remaining = int(clean.isna().sum())
    longest_gap = int(gap_len[missing].max()) if missing.any() else 0

    days_covered = len(clean) / 24
    if days_covered < MIN_DAYS:
        raise UploadError(f"Need at least {MIN_DAYS} days of data; found {days_covered:.1f}.")
    completeness = float(clean.notna().mean())
    if completeness < MIN_COMPLETENESS:
        raise UploadError(
            f"Only {completeness * 100:.0f}% of hours have readings; at least "
            f"{MIN_COMPLETENESS * 100:.0f}% are needed."
        )

    by_day = clean.groupby(clean.index.normalize()).agg(["sum", "count"])
    full_days = by_day[by_day["count"] == 24]
    daily_avg = round(float(full_days["sum"].mean()), 2) if len(full_days) else None

    warnings = [
        "Values were treated as kWh per reading interval."
        if unit == "kwh"
        else "Values were treated as average kW per reading interval."
    ]
    if remaining:
        warnings.append(
            f"{remaining} hours are still missing (longest gap {longest_gap} hours). "
            "They are ignored in forecasts and anomaly checks."
        )
    if negatives:
        warnings.append(f"{negatives} negative values were treated as missing.")
    if duplicates:
        warnings.append(f"{duplicates} duplicate timestamps were dropped (first kept).")

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    dataset_id = uuid.uuid4().hex
    clean.rename("kwh").rename_axis("datetime").to_csv(dataset_path(dataset_id))

    return {
        "dataset_id": dataset_id,
        "filename": Path(filename or "upload.csv").name,
        "detected": {
            "timestamp_column": ts_label,
            "value_column": value_label,
            "unit": unit,
            "interval_minutes": int(minutes),
        },
        "rows_read": int(len(df)),
        "start": clean.index.min().to_pydatetime(),
        "end": clean.index.max().to_pydatetime(),
        "hours": int(len(clean)),
        "days_covered": round(days_covered, 1),
        "daily_avg_kwh": daily_avg,
        "quality": {
            "duplicate_timestamps": duplicates,
            "unparseable_timestamps": bad_ts,
            "unparseable_values": bad_values,
            "negative_values_removed": negatives,
            "missing_hours_before_fill": int(missing.sum()),
            "short_gap_hours_filled": int(short.sum()),
            "remaining_missing_hours": remaining,
            "longest_gap_hours": longest_gap,
            "completeness_pct": round(completeness * 100, 1),
        },
        "warnings": warnings,
        "note": NOTE,
    }