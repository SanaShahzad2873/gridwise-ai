from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel


class DetectedFormat(BaseModel):
    timestamp_column: str
    value_column: str
    unit: Literal["kwh", "kw"]
    interval_minutes: int


class QualityReport(BaseModel):
    duplicate_timestamps: int
    unparseable_timestamps: int
    unparseable_values: int
    negative_values_removed: int
    missing_hours_before_fill: int
    short_gap_hours_filled: int
    remaining_missing_hours: int
    longest_gap_hours: int
    completeness_pct: float


class UploadResponse(BaseModel):
    dataset_id: str
    filename: str
    detected: DetectedFormat
    rows_read: int
    start: datetime
    end: datetime
    hours: int
    days_covered: float
    daily_avg_kwh: Optional[float] = None
    quality: QualityReport
    warnings: list[str]
    note: str