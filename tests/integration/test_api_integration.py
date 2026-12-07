"""Integration tests for the FastAPI app using the committed sample CSV."""

from pathlib import Path

from fastapi.testclient import TestClient

from penguin_predict.api import app

client = TestClient(app)
SAMPLE = Path(__file__).resolve().parents[1] / "data" / "penguins_small.csv"


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_sample_csv():
    with SAMPLE.open("rb") as handle:
        response = client.post(
            "/predict", files={"file": ("sample.csv", handle, "text/csv")}
        )
    assert response.status_code == 200
    body = response.json()
    assert body["n_train"] == 30
    assert body["n_test"] == 9


def test_predict_rejects_bad_csv():
    response = client.post(
        "/predict", files={"file": ("bad.csv", b"id,split\n1,train\n", "text/csv")}
    )
    assert response.status_code == 422
    assert "Missing required column" in response.json()["detail"]
