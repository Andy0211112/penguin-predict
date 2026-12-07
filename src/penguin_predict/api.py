"""FastAPI app: GET /health and POST /predict (CSV upload in form field 'file')."""

from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from penguin_predict.predictor import DEFAULT_TARGET, predict_labels

app = FastAPI(title="Tabular class predictor (TabICL)")


@app.get("/health")
def health():
    """Readiness check used by the Docker Compose healthcheck."""
    return {"status": "ok"}


@app.post("/predict")
def predict(file: UploadFile = File(...), target: str = Form(DEFAULT_TARGET)):
    """Predict the target column for the test rows of an uploaded CSV.

    Invalid input returns HTTP 422 with the same message as the CLI.
    """
    try:
        return predict_labels(file.file, target)
    except ValueError as err:
        raise HTTPException(status_code=422, detail=str(err)) from err
