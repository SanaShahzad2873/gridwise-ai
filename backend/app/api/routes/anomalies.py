from fastapi import APIRouter, HTTPException

from app.schemas.anomaly import AnomalyRequest, AnomalyResponse
from app.services.anomaly_service import run_detection
from app.services.dataset_service import DatasetNotFound

router = APIRouter(prefix="/api", tags=["anomalies"])


@router.post("/detect/anomalies", response_model=AnomalyResponse)
def detect_anomalies(req: AnomalyRequest):
    dataset_id = (req.dataset_id or "").strip() or None
    try:
        return run_detection(req.level, req.days, dataset_id)
    except DatasetNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))