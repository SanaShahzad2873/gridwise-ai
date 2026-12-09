from datetime import datetime
from typing import Literal

from pydantic import BaseModel


class ForecastRequest(BaseModel):
    horizon: Literal["24h", "7d"] = "24h"
    mode: Literal["demo"] = "demo"  # CSV upload mode will be added later


class ForecastPoint(BaseModel):
    timestamp: datetime
    kwh: float


class Driver(BaseModel):
    feature: str
    description: str
    effect_kwh: float
    direction: Literal["raised", "lowered"]


class Explanation(BaseModel):
    explained_timestamp: datetime
    summary: str
    drivers: list[Driver]
    other_kwh: float
    note: str


class ExpectedError(BaseModel):
    mae_kwh_per_hour: float
    baseline_mae_kwh_per_hour: float
    n_windows: int


class ForecastResponse(BaseModel):
    horizon: Literal["24h", "7d"]
    mode: str
    data_source: str
    history_end: datetime
    points: list[ForecastPoint]
    total_kwh: float
    peak: ForecastPoint
    estimated_monthly_kwh: float
    monthly_estimate_method: str
    expected_error: ExpectedError
    explanation: Explanation
    disclaimer: str