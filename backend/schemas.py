"""
Pydantic Schemas for FastAPI House Price Prediction API.
Defines strict input validation, response formats, and documentation schemas.
"""

from typing import Dict, Any, List, Optional
from pydantic import BaseModel, Field, ConfigDict


class HouseFeaturesRequest(BaseModel):
    """
    Input schema for house price prediction.
    Features correspond to the California Housing Dataset standard inputs.
    Strict bounds prevent nonsensical values and return HTTP 422 for invalid inputs.
    """
    MedInc: float = Field(
        ...,
        ge=0.1,
        le=20.0,
        description="Median income in block group in tens of thousands of USD (e.g., 3.87 = $38,700).",
        examples=[3.87],
    )
    HouseAge: float = Field(
        ...,
        ge=1.0,
        le=100.0,
        description="Median house age in years.",
        examples=[28.0],
    )
    AveRooms: float = Field(
        ...,
        ge=0.5,
        le=50.0,
        description="Average number of rooms per household.",
        examples=[5.4],
    )
    AveBedrms: float = Field(
        ...,
        ge=0.1,
        le=20.0,
        description="Average number of bedrooms per household.",
        examples=[1.1],
    )
    Population: float = Field(
        ...,
        ge=1.0,
        le=50000.0,
        description="Total population living in the census block group.",
        examples=[1425.0],
    )
    AveOccup: float = Field(
        ...,
        ge=0.2,
        le=50.0,
        description="Average number of household members.",
        examples=[3.0],
    )
    Latitude: float = Field(
        ...,
        ge=32.0,
        le=43.0,
        description="Block group latitude (California geographic bounds: 32.0 to 43.0).",
        examples=[34.2],
    )
    Longitude: float = Field(
        ...,
        ge=-125.0,
        le=-113.0,
        description="Block group longitude (California geographic bounds: -125.0 to -113.0).",
        examples=[-118.5],
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "MedInc": 3.87,
                "HouseAge": 28.0,
                "AveRooms": 5.4,
                "AveBedrms": 1.1,
                "Population": 1425.0,
                "AveOccup": 3.0,
                "Latitude": 34.2,
                "Longitude": -118.5,
            }
        }
    )


class PredictionResponse(BaseModel):
    """Output schema returning the model prediction and human-friendly price formatting."""
    predicted_raw: float = Field(
        ...,
        description="Raw prediction from the model in units of $100,000s.",
    )
    predicted_usd: float = Field(
        ...,
        description="Calculated dollar value (predicted_raw * 100,000).",
    )
    formatted_price: str = Field(
        ...,
        description="Formatted currency string for user-facing display (e.g. '$245,600').",
    )
    model_name: str = Field(
        ...,
        description="Name and algorithm of the model used for inference.",
    )


class HealthResponse(BaseModel):
    """Service health status schema."""
    status: str = Field("healthy", description="Current service health status.")
    model_loaded: bool = Field(..., description="Whether the ML model is currently loaded in memory.")
    timestamp: str = Field(..., description="Current ISO UTC timestamp.")


class ModelInfoResponse(BaseModel):
    """Schema for model metadata, features, and real evaluation metrics."""
    model_name: str
    algorithm: str
    trained_at: str
    features: List[str]
    metrics: Dict[str, float]
    all_models: Optional[Dict[str, Dict[str, float]]] = None
    feature_metadata: Optional[Dict[str, Any]] = None
