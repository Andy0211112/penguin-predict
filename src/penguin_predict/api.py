"""FastAPI app: GET /health and POST /predict (CSV upload in form field 'file')."""

from fastapi import FastAPI, File, HTTPException, UploadFile

from penguin_predict.predictor import predict_species

app = FastAPI(title="Penguin species predictor")


@app.get("/health")
def health():
    """Readiness check used by the Docker Compose healthcheck."""
    return {"status": "ok"}


@app.post("/predict")
def predict(file: UploadFile = File(...)):
    """Predict species for the test rows of an uploaded CSV and report accuracy.

    Invalid input returns HTTP 422 with the same message as the CLI.
    """
    try:
        return predict_species(file.file)
    except ValueError as err:
        raise HTTPException(status_code=422, detail=str(err)) from err
