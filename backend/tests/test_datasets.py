import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app.main import app

PROFILE = np.array([
    0.9, 0.8, 0.8, 0.7, 0.5, 0.4, 0.4, 0.6, 0.6, 0.5, 0.6, 0.8,
    1.0, 1.2, 1.4, 1.5, 1.5, 1.4, 1.4, 1.5, 1.7, 1.8, 1.5, 1.1,
])
SPIKES = ["2026-06-10 03:00", "2026-06-15 11:00", "2026-06-22 04:00"]


def _household(days, spikes=(), trend=0.0):
    idx = pd.date_range("2026-05-01", periods=days * 24, freq="h")
    rng = np.random.default_rng(1)
    growth = 1 + trend * (np.arange(len(idx)) / 24)
    kwh = PROFILE[idx.hour] * growth * rng.lognormal(0.0, 0.1, len(idx))
    for t in spikes:
        kwh[idx.get_loc(pd.Timestamp(t))] *= 4
    return pd.DataFrame({"timestamp": idx, "kwh": kwh.round(3)})


def _upload(client, df):
    files = {"file": ("data.csv", df.to_csv(index=False).encode(), "text/csv")}
    r = client.post("/api/upload/csv", files=files)
    assert r.status_code == 200, r.text
    return r.json()["dataset_id"]


def _detect(client, ds, **extra):
    body = {"level": "balanced", "days": 30, "dataset_id": ds, **extra}
    return client.post("/api/detect/anomalies", json=body)


def test_injected_spikes_are_found_in_uploaded_data():
    with TestClient(app) as client:
        ds = _upload(client, _household(60, SPIKES))
        try:
            r = _detect(client, ds)
        finally:
            client.delete(f"/api/upload/{ds}")
    assert r.status_code == 200
    body = r.json()
    found = {a["timestamp"][:16] for a in body["anomalies"]}
    for t in SPIKES:
        assert t.replace(" ", "T") in found
    assert body["synthetic_test"] is None
    assert body["dataset_id"] == ds
    assert "your own" in body["method"]


def test_rising_usage_does_not_flood_alerts():
    with TestClient(app) as client:
        ds = _upload(client, _household(60, SPIKES, trend=0.004))
        try:
            r = _detect(client, ds)
        finally:
            client.delete(f"/api/upload/{ds}")
    assert r.status_code == 200
    body = r.json()
    assert body["anomaly_count"] / body["hours_checked"] < 0.12
    found = {a["timestamp"][:16] for a in body["anomalies"]}
    for t in SPIKES:
        assert t.replace(" ", "T") in found


def test_uploaded_data_needs_enough_history():
    with TestClient(app) as client:
        ds = _upload(client, _household(18))
        try:
            r = client.post("/api/detect/anomalies", json={"dataset_id": ds})
        finally:
            client.delete(f"/api/upload/{ds}")
    assert r.status_code == 422
    assert "days of data" in r.json()["detail"]


def test_unknown_and_malformed_dataset_ids():
    with TestClient(app) as client:
        missing = client.post("/api/detect/anomalies", json={"dataset_id": "0" * 32})
        bad = client.post("/api/detect/anomalies", json={"dataset_id": "bad"})
    assert missing.status_code == 404
    assert bad.status_code == 422


def test_blank_dataset_id_means_demo_data():
    with TestClient(app) as client:
        r = client.post("/api/detect/anomalies", json={"dataset_id": "  "})
    assert r.status_code == 200
    body = r.json()
    assert body["dataset_id"] is None
    assert "French" in body["disclaimer"]