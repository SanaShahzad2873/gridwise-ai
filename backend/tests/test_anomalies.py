from fastapi.testclient import TestClient

from app.main import app


def test_balanced_returns_consistent_results():
    with TestClient(app) as client:
        r = client.post("/api/detect/anomalies", json={"level": "balanced", "days": 30})
    assert r.status_code == 200
    body = r.json()
    assert body["hours_checked"] > 0
    assert body["spike_count"] + body["drop_count"] == body["anomaly_count"]
    assert len(body["anomalies"]) <= body["anomaly_count"]
    assert body["synthetic_test"] is not None
    scores = [a["score"] for a in body["anomalies"]]
    assert scores == sorted(scores, reverse=True)


def test_higher_sensitivity_flags_more_hours():
    counts = {}
    with TestClient(app) as client:
        for level in ["low", "balanced", "high"]:
            r = client.post("/api/detect/anomalies", json={"level": level, "days": 60})
            counts[level] = r.json()["anomaly_count"]
    assert counts["low"] <= counts["balanced"] <= counts["high"]


def test_synthetic_test_only_reported_for_balanced():
    with TestClient(app) as client:
        r = client.post("/api/detect/anomalies", json={"level": "high"})
    assert r.json()["synthetic_test"] is None


def test_invalid_input_is_rejected():
    with TestClient(app) as client:
        assert client.post("/api/detect/anomalies", json={"level": "extreme"}).status_code == 422
        assert client.post("/api/detect/anomalies", json={"days": 500}).status_code == 422