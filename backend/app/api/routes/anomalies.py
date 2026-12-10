from fastapi import APIRouter, HTTPException

from app.schemas.anomaly import AnomalyRequest, AnomalyResponse
from app.services.anomaly_service import run_detection

router = APIRouter(prefix="/api", tags=["anomalies"])


@router.post("/detect/anomalies", response_model=AnomalyResponse)
def detect_anomalies(req: AnomalyRequest):
    try:
        return run_detection(req.level, req.days)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))