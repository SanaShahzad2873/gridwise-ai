from fastapi import APIRouter, HTTPException, Query

from app.schemas.analytics import ConsumptionResponse, OverviewResponse
from app.services.analytics_service import get_consumption, get_overview

router = APIRouter(prefix="/api/analytics", tags=["analytics"])


@router.get("/overview", response_model=OverviewResponse)
def analytics_overview():
    try:
        return get_overview()
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@router.get("/consumption", response_model=ConsumptionResponse)
def analytics_consumption(days: int = Query(30, ge=7, le=90)):
    try:
        return get_consumption(days)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))