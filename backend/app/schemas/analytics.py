import datetime as dt
from typing import Optional

from pydantic import BaseModel


class DailyPoint(BaseModel):
    date: dt.date
    total_kwh: float
    segment: str


class HourlyProfilePoint(BaseModel):
    hour: int
    weekday_kwh: Optional[float] = None
    weekend_kwh: Optional[float] = None


class SegmentSummary(BaseModel):
    segment: str
    days: int
    avg_total_kwh: float
    avg_peak_share_pct: float
    training_avg_total_kwh: float
    training_peak_share_pct: float
    training_night_share_pct: float

class ConsumptionResponse(BaseModel):
    data_source: str
    window_start: dt.date
    window_end: dt.date
    complete_days: int
    incomplete_days_excluded: int
    daily: list[DailyPoint]
    hourly_profile: list[HourlyProfilePoint]
    weekend_definition: str
    peak_hour: int
    segments: list[SegmentSummary]
    segmentation_note: str
    disclaimer: str


class DayStat(BaseModel):
    date: dt.date
    total_kwh: float


class AnomalySummary(BaseModel):
    level: str
    window_days: int
    count: int
    spikes: int
    drops: int


class OverviewResponse(BaseModel):
    data_source: str
    window_start: dt.date
    window_end: dt.date
    complete_days: int
    avg_daily_kwh: float
    previous_avg_daily_kwh: Optional[float] = None
    change_pct: Optional[float] = None
    highest_day: DayStat
    lowest_day: DayStat
    latest_day: DayStat
    latest_day_segment: str
    segment_days: dict[str, int]
    peak_hour: int
    estimated_monthly_kwh: float
    monthly_estimate_method: str
    anomalies: AnomalySummary
    disclaimer: str