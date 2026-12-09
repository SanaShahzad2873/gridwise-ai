from fastapi.testclient import TestClient

from app.main import app


def test_forecast_24h():
    with TestClient(app) as client:
        r = client.post("/api/predict/forecast", json={"horizon": "24h"})
    assert r.status_code == 200
    body = r.json()
    assert len(body["points"]) == 24
    assert all(p["kwh"] >= 0 for p in body["points"])
    assert abs(sum(p["kwh"] for p in body["points"]) - body["total_kwh"]) < 0.05
    assert "French" in body["disclaimer"]


def test_forecast_7d_has_168_points():
    with TestClient(app) as client:
        r = client.post("/api/predict/forecast", json={"horizon": "7d"})
    assert r.status_code == 200
    assert len(r.json()["points"]) == 168


def test_invalid_horizon_is_rejected():
    with TestClient(app) as client:
        r = client.post("/api/predict/forecast", json={"horizon": "30d"})
    assert r.status_code == 422