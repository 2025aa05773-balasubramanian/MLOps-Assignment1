import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, ConfigDict, Field
from prometheus_client import Counter, Histogram, CONTENT_TYPE_LATEST, generate_latest
from src.data import FEATURES

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("heart_api")
REQUESTS = Counter("heart_prediction_requests_total", "Prediction requests", ["status"])
LATENCY = Histogram("heart_prediction_seconds", "Prediction inference latency")
class Patient(BaseModel):
    model_config = ConfigDict(extra="forbid")
    age: float = Field(ge=1, le=120)
    sex: int = Field(ge=0, le=1)
    cp: int = Field(ge=1, le=4)
    trestbps: float = Field(gt=0, le=300)
    chol: float = Field(gt=0, le=700)
    fbs: int = Field(ge=0, le=1)
    restecg: int = Field(ge=0, le=2)
    thalach: float = Field(gt=0, le=250)
    exang: int = Field(ge=0, le=1)
    oldpeak: float = Field(ge=0, le=10)
    slope: int = Field(ge=1, le=3)
    ca: int | None = Field(default=None, ge=0, le=3)
    thal: Literal[3, 6, 7] | None = None

@asynccontextmanager
async def lifespan(app):
    path = Path(os.getenv("MODEL_PATH", "artifacts/model.joblib"))
    app.state.model = joblib.load(path) if path.exists() else None
    yield
app = FastAPI(title="Heart Disease Educational API", lifespan=lifespan)
@app.get("/health")
def health():
    if app.state.model is None: raise HTTPException(503, "Model unavailable; train it first")
    return {"status": "ready"}
@app.get("/metrics")
def metrics(): return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
@app.post("/predict")
def predict(patient: Patient):
    if app.state.model is None:
        REQUESTS.labels(status="unavailable").inc(); raise HTTPException(503, "Model unavailable; train it first")
    try:
        with LATENCY.time():
            frame = pd.DataFrame([patient.model_dump()], columns=FEATURES).astype(float)
            probability = float(app.state.model.predict_proba(frame)[0, 1])
        REQUESTS.labels(status="success").inc(); logger.info("prediction status=success")
        return {"prediction": int(probability >= .5), "probability_disease": probability, "confidence": max(probability, 1-probability)}
    except Exception:
        REQUESTS.labels(status="error").inc(); logger.exception("prediction failed"); raise HTTPException(500, "Prediction failed")
