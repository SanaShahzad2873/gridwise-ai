from fastapi.testclient import TestClient

from app.main import app

SEGMENTS = {"Low consumption", "Moderate consumption", "Peak-hour heavy", "High consumption"}


def test_overview_is_consistent():
    with TestClient(app) as client:
        r = client.get("/api/analytics/overview")
    assert r.status_code == 200
    b = r.json()
    assert b["avg_daily_kwh"] > 0
    assert sum(b["segment_days"].values()) == b["complete_days"]
    assert b["highest_day"]["total_kwh"] >= b["lowest_day"]["total_kwh"]
    assert set(b["segment_days"]) <= SEGMENTS
    assert abs(b["estimated_monthly_kwh"] - b["avg_daily_kwh"] * 30) < 1.0


def test_consumption_is_consistent():
    with TestClient(app) as client:
        r = client.get("/api/analytics/consumption", params={"days": 30})
    assert r.status_code == 200
    b = r.json()
    assert len(b["daily"]) == b["complete_days"]
    assert b["complete_days"] + b["incomplete_days_excluded"] == 30
    assert len(b["hourly_profile"]) == 24
    assert all(d["total_kwh"] > 0 for d in b["daily"])
    assert {d["segment"] for d in b["daily"]} <= SEGMENTS
    assert 0 <= b["peak_hour"] <= 23


def test_days_out_of_range_is_rejected():
    with TestClient(app) as client:
        assert client.get("/api/analytics/consumption", params={"days": 3}).status_code == 422
        assert client.get("/api/analytics/consumption", params={"days": 200}).status_code == 422