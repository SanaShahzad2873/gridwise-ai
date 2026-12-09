"""Loads all trained models and demo data once and shares them."""
from functools import lru_cache
import json

import joblib
import pandas as pd
import shap

from app.core.config import ARTIFACTS_DIR, DATA_DIR


def _read_json(name: str) -> dict:
    return json.loads((ARTIFACTS_DIR / name).read_text(encoding="utf-8"))


class ModelRegistry:
    def __init__(self) -> None:
        # Forecasting
        self.forecaster = joblib.load(ARTIFACTS_DIR / "xgb_forecaster.joblib")
        self.explainer = shap.TreeExplainer(self.forecaster)
        self.forecast_meta = _read_json("forecast_metrics.json")
        self.features = self.forecast_meta["features"]

        # Anomaly detection
        self.isolation_forest = joblib.load(ARTIFACTS_DIR / "isolation_forest.joblib")
        self.anomaly_config = _read_json("anomaly_config.json")
        self.typical = pd.read_csv(ARTIFACTS_DIR / "typical_usage.csv")

        # Day clustering
        self.day_clusters = joblib.load(ARTIFACTS_DIR / "day_clusters.joblib")
        self.cluster_config = _read_json("cluster_config.json")

        # Demo data (French household data, UCI)
        self.demo_history = pd.read_csv(
            DATA_DIR / "demo_history.csv", index_col="datetime", parse_dates=True
        )["kwh"]


@lru_cache
def get_registry() -> ModelRegistry:
    return ModelRegistry()