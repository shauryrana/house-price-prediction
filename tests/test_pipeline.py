"""
Unit tests for the Machine Learning preprocessing and training pipeline.
Validates pipeline construction, transformation logic, and model training on sample data.
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression

from ml.config import NUMERIC_FEATURES, TARGET_NAME
from ml.train import build_preprocessor, evaluate_predictions, clean_dataset


@pytest.fixture
def sample_housing_data():
    """Generates a reproducible small sample dataset mimicking California Housing."""
    np.random.seed(42)
    n_samples = 60
    data = {
        "MedInc": np.random.uniform(1.0, 10.0, size=n_samples),
        "HouseAge": np.random.uniform(5.0, 50.0, size=n_samples),
        "AveRooms": np.random.uniform(3.0, 8.0, size=n_samples),
        "AveBedrms": np.random.uniform(0.8, 1.5, size=n_samples),
        "Population": np.random.uniform(200.0, 3000.0, size=n_samples),
        "AveOccup": np.random.uniform(1.5, 4.5, size=n_samples),
        "Latitude": np.random.uniform(33.0, 40.0, size=n_samples),
        "Longitude": np.random.uniform(-122.0, -116.0, size=n_samples),
        TARGET_NAME: np.random.uniform(0.5, 5.0, size=n_samples),
    }
    return pd.DataFrame(data)


def test_build_preprocessor():
    """Ensures the ColumnTransformer properly registers numeric features and transformers."""
    preprocessor = build_preprocessor()
    assert preprocessor is not None
    transformer_names = [name for name, _, _ in preprocessor.transformers]
    assert "num" in transformer_names


def test_clean_dataset_removes_extreme_outliers(sample_housing_data):
    """Verifies that clean_dataset filters out physically impossible extreme anomalies."""
    # Inject an extreme outlier
    corrupted_data = sample_housing_data.copy()
    corrupted_data.loc[0, "AveRooms"] = 999.0
    corrupted_data.loc[1, "AveOccup"] = 500.0

    cleaned = clean_dataset(corrupted_data)
    assert len(cleaned) == len(sample_housing_data) - 2
    assert (cleaned["AveRooms"] > 50).sum() == 0
    assert (cleaned["AveOccup"] > 50).sum() == 0


def test_pipeline_trains_on_small_sample(sample_housing_data):
    """Tests that the full Pipeline (preprocessor + model) trains and predicts on small sample data."""
    X = sample_housing_data[NUMERIC_FEATURES]
    y = sample_housing_data[TARGET_NAME]

    preprocessor = build_preprocessor()
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", LinearRegression())
    ])

    model.fit(X, y)
    predictions = model.predict(X)

    assert len(predictions) == len(y)
    assert not np.isnan(predictions).any()
    assert isinstance(predictions[0], float)


def test_evaluate_predictions_metrics():
    """Tests metric calculation functions for R2, MAE, and RMSE."""
    y_true = np.array([2.0, 3.0, 4.0, 5.0])
    y_pred = np.array([2.1, 2.9, 4.2, 4.8])

    metrics = evaluate_predictions(y_true, y_pred)
    assert "r2" in metrics
    assert "mae" in metrics
    assert "rmse" in metrics
    assert metrics["r2"] > 0.9  # Close predictions should yield high R2
    assert metrics["mae"] > 0.0
    assert metrics["rmse"] > 0.0
