from fastapi import APIRouter

from app.core.config import settings
from app.services.model_registry import get_registry

router = APIRouter(prefix="/api", tags=["health"])


@router.get("/health")
def health_check():
    reg = get_registry()
    return {
        "status": "ok",
        "app": settings.app_name,
        "environment": settings.environment,
        "assistant_enabled": bool(settings.anthropic_api_key),
        "models_loaded": True,
        "forecast_model": "XGBoost",
        "demo_data_end": str(reg.demo_history.index.max()),
    }