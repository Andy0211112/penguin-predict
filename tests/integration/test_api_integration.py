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


def test_predict_with_custom_target():
    csv = (
        b"id,split,label,x1,x2\n"
        b"1,train,a,0.1,1.0\n2,train,a,0.2,1.1\n"
        b"3,train,b,5.0,9.0\n4,train,b,5.2,9.1\n"
        b"5,test,a,0.15,1.05\n"
    )
    response = client.post(
        "/predict",
        files={"file": ("other.csv", csv, "text/csv")},
        data={"target": "label"},
    )
    assert response.status_code == 200
    assert response.json()["n_test"] == 1
