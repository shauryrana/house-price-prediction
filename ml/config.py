"""
Central configuration for the House Price Prediction ML pipeline and application.
Defines paths, feature schemas, random seeds, and modeling parameters.
"""

from pathlib import Path

# Base Paths
BASE_DIR = Path(__file__).resolve().parent.parent
ML_DIR = BASE_DIR / "ml"
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODELS_DIR / "best_model.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"
FEATURE_IMPORTANCE_PATH = MODELS_DIR / "feature_importance.png"

# Reproducibility Seed
RANDOM_STATE = 42

# Data Splitting
TEST_SIZE = 0.2
CV_FOLDS = 5

# Dataset Feature Definitions (California Housing Dataset)
# Raw features supplied by the user/client
NUMERIC_FEATURES = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
]

CATEGORICAL_FEATURES = []  # California Housing has no native categorical columns

TARGET_NAME = "HousePrice"

# Feature boundaries and descriptions for validation and UI
FEATURE_METADATA = {
    "MedInc": {
        "label": "Median Income (tens of thousands $)",
        "min": 0.4,
        "max": 15.0,
        "default": 3.87,
        "description": "Median income in block group (e.g., 3.87 = $38,700)",
    },
    "HouseAge": {
        "label": "Median House Age (years)",
        "min": 1.0,
        "max": 52.0,
        "default": 28.0,
        "description": "Median age of houses in block group",
    },
    "AveRooms": {
        "label": "Average Rooms per Household",
        "min": 0.5,
        "max": 15.0,
        "default": 5.4,
        "description": "Average number of rooms per household",
    },
    "AveBedrms": {
        "label": "Average Bedrooms per Household",
        "min": 0.2,
        "max": 5.0,
        "default": 1.1,
        "description": "Average number of bedrooms per household",
    },
    "Population": {
        "label": "Block Group Population",
        "min": 5.0,
        "max": 35000.0,
        "default": 1425.0,
        "description": "Total population living in the block group",
    },
    "AveOccup": {
        "label": "Average Household Occupancy",
        "min": 0.5,
        "max": 10.0,
        "default": 3.0,
        "description": "Average number of household members",
    },
    "Latitude": {
        "label": "Latitude",
        "min": 32.5,
        "max": 42.0,
        "default": 34.2,
        "description": "Block group latitude (California coordinates: ~32.5 to 42.0)",
    },
    "Longitude": {
        "label": "Longitude",
        "min": -124.5,
        "max": -114.0,
        "default": -118.5,
        "description": "Block group longitude (California coordinates: ~-124.5 to -114.0)",
    },
}
