"""
Integration tests for the FastAPI service endpoints.
Tests /health, /model-info, /predict input validation, and HTTP 422 error cases.
"""

import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.predictor import predictor


@pytest.fixture(scope="module")
def client():
    """Create a FastAPI test client with lifespan events triggered."""
    with TestClient(app) as test_client:
        yield test_client


def test_health_endpoint(client):
    """GET /health should return 200 with healthy status."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "model_loaded" in data
    assert "timestamp" in data


def test_predict_endpoint_valid_input(client):
    """POST /predict with valid California housing features should return predicted price."""
    # Ensure model is available (if trained or mocked)
    payload = {
        "MedInc": 4.5,
        "HouseAge": 30.0,
        "AveRooms": 6.0,
        "AveBedrms": 1.1,
        "Population": 1200.0,
        "AveOccup": 2.8,
        "Latitude": 37.8,
        "Longitude": -122.2,
    }
    response = client.post("/predict", json=payload)
    if predictor.is_loaded:
        assert response.status_code == 200
        data = response.json()
        assert "predicted_raw" in data
        assert "predicted_usd" in data
        assert "formatted_price" in data
        assert data["predicted_usd"] > 0
        assert data["formatted_price"].startswith("$")
    else:
        # If model is not trained yet, it must strictly return 503
        assert response.status_code == 503


def test_predict_endpoint_invalid_bounds_returns_422(client):
    """POST /predict with out-of-bounds features must return 422 Unprocessable Entity."""
    # Negative income and invalid latitude
    invalid_payload = {
        "MedInc": -2.0,  # ge=0.1 required
        "HouseAge": 30.0,
        "AveRooms": 6.0,
        "AveBedrms": 1.1,
        "Population": 1200.0,
        "AveOccup": 2.8,
        "Latitude": 95.0,  # California latitude max is 43.0
        "Longitude": -122.2,
    }
    response = client.post("/predict", json=invalid_payload)
    assert response.status_code == 422
    errors = response.json().get("detail", [])
    assert len(errors) > 0


def test_predict_endpoint_missing_fields_returns_422(client):
    """POST /predict with missing required fields must return 422."""
    incomplete_payload = {
        "MedInc": 5.0,
        "HouseAge": 25.0,
        # Missing other required fields
    }
    response = client.post("/predict", json=incomplete_payload)
    assert response.status_code == 422


def test_model_info_endpoint(client):
    """GET /model-info should return model metadata and real metrics when available."""
    response = client.get("/model-info")
    if predictor.metrics_path.exists():
        assert response.status_code == 200
        data = response.json()
        assert "model_name" in data
        assert "features" in data
        assert "metrics" in data
        assert "r2" in data["metrics"]
    else:
        assert response.status_code == 503
