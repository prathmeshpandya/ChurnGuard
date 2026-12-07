"""ChurnGuard prediction service (FastAPI).

Run it:
    uv run uvicorn churnguard.api:app --reload
Then open http://127.0.0.1:8000/docs to try every endpoint in the browser.

Endpoints:
    GET  /health          is the service up, and which models are loaded
    GET  /models          threshold, costs and test metrics of each model
    POST /predict/telco   churn predictions + reasons for telecom customers
    POST /predict/bank    churn predictions + reasons for bank customers
"""

from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

from churnguard.config import DATASETS
from churnguard.predict import ChurnPredictor
from churnguard.schemas import BankRequest, ModelInfo, PredictResponse, TelcoRequest

# Loaded once at startup and reused by every request. Loading a model takes far longer than
# a prediction, so loading it per request would make every call slow.
predictors: dict[str, ChurnPredictor] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Code before `yield` runs once when the server starts, code after it when it stops.

    If a model file is missing, the server fails to start with a clear error, instead of
    starting and then failing on the first request.
    """
    for name in DATASETS:
        predictors[name] = ChurnPredictor.from_saved(name)
    yield
    predictors.clear()


app = FastAPI(
    title="ChurnGuard API",
    version="1.0.0",
    description="Predicts which customers are likely to leave, and explains why.",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict:
    """Used by Docker and hosting platforms to check the service is alive."""
    return {"status": "ok", "models_loaded": sorted(predictors)}


@app.get("/models", response_model=list[ModelInfo])
def list_models() -> list[dict]:
    return [
        {
            "dataset": name,
            "threshold": predictor.threshold,
            "costs": predictor.bundle["costs"],
            "feature_columns": predictor.feature_columns,
            "test_metrics": predictor.bundle["test_metrics"],
        }
        for name, predictor in predictors.items()
    ]


def _predict(dataset: str, customers: list[BaseModel]) -> dict:
    """Shared by both /predict endpoints: validated customers -> DataFrame -> predictions."""
    # model_dump() turns each validated customer into a plain dict: one dict = one table row.
    rows = pd.DataFrame([customer.model_dump() for customer in customers])
    return {"dataset": dataset, "predictions": predictors[dataset].predict(rows)}


# Plain `def` (not `async def`): FastAPI runs these in a pool of worker threads, so a slow,
# CPU-heavy prediction doesn't block other requests from being received.
@app.post("/predict/telco", response_model=PredictResponse)
def predict_telco(request: TelcoRequest) -> dict:
    return _predict("telco", request.customers)


@app.post("/predict/bank", response_model=PredictResponse)
def predict_bank(request: BankRequest) -> dict:
    return _predict("bank", request.customers)
