"""Loads the data a request should run on: the demo data or an uploaded dataset."""
from dataclasses import dataclass

import pandas as pd

from app.services.model_registry import get_registry
from app.services.upload_service import dataset_path

DEMO_SOURCE = "UCI Individual Household Electric Power Consumption (France), demo mode"


class DatasetNotFound(Exception):
    """The requested dataset id does not exist (it was never uploaded or was deleted)."""


@dataclass
class Dataset:
    series: pd.Series
    is_demo: bool
    source: str
    dataset_id: str | None = None


def load_dataset(dataset_id: str | None) -> Dataset:
    if dataset_id is None:
        return Dataset(get_registry().demo_history, True, DEMO_SOURCE)
    path = dataset_path(dataset_id)  # raises UploadError (a ValueError) for a malformed id
    if not path.exists():
        raise DatasetNotFound("Dataset not found. Please upload the file again.")
    series = pd.read_csv(path, index_col="datetime", parse_dates=True)["kwh"]
    return Dataset(series, False, f"Your uploaded file (dataset {dataset_id[:8]})", dataset_id)