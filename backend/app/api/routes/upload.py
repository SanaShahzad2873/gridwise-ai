from typing import Literal, Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.schemas.upload import UploadResponse
from app.services.upload_service import MAX_BYTES, UploadError, dataset_path, process_upload

router = APIRouter(prefix="/api", tags=["upload"])


@router.post("/upload/csv", response_model=UploadResponse)
def upload_csv(
    file: UploadFile = File(...),
    value_unit: Literal["kwh", "kw"] = Form("kwh"),
    day_first: bool = Form(False),
    timestamp_column: Optional[str] = Form(None),
    value_column: Optional[str] = Form(None),
):
    timestamp_column = (timestamp_column or "").strip() or None
    value_column = (value_column or "").strip() or None

    if not (file.filename or "").lower().endswith(".csv"):
        raise HTTPException(status_code=415, detail="Please upload a .csv file.")
    raw = file.file.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise HTTPException(status_code=413, detail="File is larger than 10 MB.")
    try:
        return process_upload(raw, file.filename, value_unit, day_first, timestamp_column, value_column)
    except UploadError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@router.delete("/upload/{dataset_id}")
def delete_upload(dataset_id: str):
    try:
        path = dataset_path(dataset_id)
    except UploadError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    if not path.exists():
        raise HTTPException(status_code=404, detail="Dataset not found.")
    path.unlink()
    return {"deleted": True}