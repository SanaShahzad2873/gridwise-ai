from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field


class AnomalyRequest(BaseModel):
    level: Literal["low", "balanced", "high"] = "balanced"
    days: int = Field(30, ge=1, le=90)  # how many recent days to scan
    dataset_id: Optional[str] = None  # None = demo data


class AnomalyItem(BaseModel):
    timestamp: datetime
    kwh: float
    expected_kwh: float
    deviation_kwh: float
    type: Literal["spike", "drop"]
    times_vs_typical: float
    score: float
    explanation: str


class AnomalyResponse(BaseModel):
    level: str
    threshold_percentile: int
    data_source: str
    dataset_id: Optional[str] = None
    method: str
    window_start: datetime
    window_end: datetime
    days_scanned: int
    hours_checked: int
    anomaly_count: int
    spike_count: int
    drop_count: int
    anomalies: list[AnomalyItem]
    synthetic_test: Optional[dict] = None
    disclaimer: str