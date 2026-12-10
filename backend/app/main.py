from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.api.routes import analytics, anomalies, forecast, health, upload
from app.core.config import settings
from app.services.model_registry import get_registry


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_registry()  # models ek baar load, server chalne se pehle
    yield


app = FastAPI(
    title="GridWise AI API",
    description=(
        "Smart energy intelligence platform. Models are trained on French "
        "household data and are not validated for Pakistani households."
    ),
    version="0.2.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router)
app.include_router(forecast.router)
app.include_router(anomalies.router)
app.include_router(analytics.router)
app.include_router(upload.router)