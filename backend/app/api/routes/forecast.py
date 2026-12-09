from fastapi import APIRouter, HTTPException

from app.schemas.forecast import ForecastRequest, ForecastResponse
from app.services.forecast_service import run_forecast

router = APIRouter(prefix="/api", tags=["forecast"])


@router.post("/predict/forecast", response_model=ForecastResponse)
def predict_forecast(req: ForecastRequest):
    try:
        return run_forecast(req.horizon)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))