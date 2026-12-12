import pandas as pd
from fastapi.testclient import TestClient

from app.main import app
from app.services.upload_service import UPLOAD_DIR


def _post(client, df, filename="data.csv", **form):
    files = {"file": (filename, df.to_csv(index=False).encode(), "text/csv")}
    return client.post("/api/upload/csv", files=files, data=form)


def _cleanup(body):
    (UPLOAD_DIR / f"{body['dataset_id']}.csv").unlink(missing_ok=True)


def _hourly(days=20, value=1.0):
    idx = pd.date_range("2026-05-01", periods=days * 24, freq="h")
    return pd.DataFrame({"timestamp": idx, "kwh": value})


def test_valid_hourly_upload():
    with TestClient(app) as client:
        r = _post(client, _hourly())
    assert r.status_code == 200
    b = r.json()
    _cleanup(b)
    assert len(b["dataset_id"]) == 32
    assert b["hours"] == 480
    assert b["detected"]["value_column"] == "kwh"
    assert b["quality"]["completeness_pct"] == 100.0
    assert b["daily_avg_kwh"] == 24.0


def test_date_time_columns_and_15_minute_readings():
    idx = pd.date_range("2026-05-01", periods=15 * 96, freq="15min")
    df = pd.DataFrame(
        {"Date": idx.strftime("%d/%m/%Y"), "Time": idx.strftime("%H:%M:%S"), "Units": 0.1}
    )
    with TestClient(app) as client:
        r = _post(client, df, day_first="true")
    assert r.status_code == 200
    b = r.json()
    _cleanup(b)
    assert b["detected"]["interval_minutes"] == 15
    assert b["hours"] == 360
    assert b["start"].startswith("2026-05-01")
    assert abs(b["daily_avg_kwh"] - 9.6) < 0.01


def test_gaps_are_reported_and_only_short_gaps_filled():
    df = _hourly().drop(index=[100, 101] + list(range(300, 310)))
    with TestClient(app) as client:
        r = _post(client, df)
    assert r.status_code == 200
    q = r.json()["quality"]
    _cleanup(r.json())
    assert q["missing_hours_before_fill"] == 12
    assert q["short_gap_hours_filled"] == 2
    assert q["remaining_missing_hours"] == 10
    assert q["longest_gap_hours"] == 10


def test_negative_values_are_treated_as_missing():
    df = _hourly()
    df.loc[50, "kwh"] = -5.0
    with TestClient(app) as client:
        r = _post(client, df)
    assert r.status_code == 200
    q = r.json()["quality"]
    _cleanup(r.json())
    assert q["negative_values_removed"] == 1
    assert q["short_gap_hours_filled"] == 1


def test_too_short_file_is_rejected():
    with TestClient(app) as client:
        r = _post(client, _hourly(days=5))
    assert r.status_code == 422
    assert "14 days" in r.json()["detail"]


def test_daily_readings_are_rejected():
    idx = pd.date_range("2026-05-01", periods=30, freq="D")
    df = pd.DataFrame({"timestamp": idx, "kwh": 20.0})
    with TestClient(app) as client:
        r = _post(client, df)
    assert r.status_code == 422
    assert "hourly" in r.json()["detail"]


def test_non_csv_file_is_rejected():
    with TestClient(app) as client:
        r = _post(client, _hourly(), filename="data.txt")
    assert r.status_code == 415


def test_delete_flow_and_id_validation():
    with TestClient(app) as client:
        body = _post(client, _hourly()).json()
        assert client.delete(f"/api/upload/{body['dataset_id']}").status_code == 200
        assert client.delete(f"/api/upload/{body['dataset_id']}").status_code == 404
        assert client.delete("/api/upload/not-a-valid-id").status_code == 422

def test_blank_optional_columns_are_ignored():
    with TestClient(app) as client:
        r = _post(client, _hourly(), timestamp_column="  ", value_column="")
    assert r.status_code == 200
    _cleanup(r.json())