"""
FastAPI Application for California House Price Prediction.

Exposes REST API endpoints:
- GET  /health      : Service health and model status
- GET  /model-info  : Real evaluation metrics, active model name, and feature list
- POST /predict     : Validate inputs via Pydantic and return price prediction
- GET  /docs        : Interactive Swagger UI documentation
"""

import logging
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from fastapi import FastAPI, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.schemas import (
    HouseFeaturesRequest,
    PredictionResponse,
    HealthResponse,
    ModelInfoResponse,
)
from backend.predictor import predictor

# Configure structured logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("house_prediction.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan context manager.
    Loads the machine learning model pipeline once into memory at application startup.
    """
    logger.info("Initializing FastAPI application...")
    loaded = predictor.load()
    if loaded:
        logger.info("Model pipeline loaded and ready for inference.")
    else:
        logger.warning(
            "Model file not found at startup. "
            "Inference requests will return HTTP 503 until 'python -m ml.train' is run."
        )
    yield
    logger.info("Shutting down FastAPI application...")


app = FastAPI(
    title="House Price Prediction API",
    description=(
        "Production-ready REST API for California house price estimation. "
        "Built with FastAPI, Scikit-learn, and Pydantic validation."
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# Enable CORS for React frontend (Vite default: http://localhost:5173)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "*",  # Permissive for local development
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check endpoint",
    tags=["System"],
)
async def health_check():
    """
    Returns service health status and indicates whether the ML model is currently loaded in memory.
    """
    return HealthResponse(
        status="healthy",
        model_loaded=predictor.is_loaded,
        timestamp=datetime.now(timezone.utc).isoformat(),
    )


@app.get(
    "/model-info",
    response_model=ModelInfoResponse,
    summary="Get model metadata and real evaluation metrics",
    tags=["Model"],
)
async def get_model_info():
    """
    Returns the active model name, training timestamp, feature list, and
    REAL evaluation metrics (R2, MAE, RMSE) read from models/metrics.json.
    """
    info = predictor.get_info()
    return ModelInfoResponse(**info)


@app.post(
    "/predict",
    response_model=PredictionResponse,
    status_code=status.HTTP_200_OK,
    summary="Predict house price from features",
    tags=["Prediction"],
)
async def predict_house_price(features: HouseFeaturesRequest):
    """
    Accepts raw housing features as JSON, performs strict Pydantic bounds validation,
    and returns the predicted house price in USD.
    
    Validation:
    - Returns HTTP 422 if any feature is missing, wrong type, or outside physical California bounds.
    - Returns HTTP 503 if the ML model has not been trained or is missing.
    """
    logger.info(f"Received prediction request: MedInc={features.MedInc}, AveRooms={features.AveRooms}")
    result = predictor.predict(features.model_dump())
    logger.info(f"Predicted price: {result['formatted_price']} ({result['predicted_usd']} USD)")
    return PredictionResponse(**result)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=True)
