"""
Standalone evaluation script to load the saved best model and print test metrics.
Can be executed directly with: python -m ml.evaluate
"""

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

from ml.config import (
    MODEL_PATH,
    METRICS_PATH,
    RANDOM_STATE,
    TEST_SIZE,
    NUMERIC_FEATURES,
    TARGET_NAME,
)


def load_saved_model(model_path: Path):
    """Load the serialized scikit-learn pipeline."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at '{model_path}'. "
            "Please run 'python -m ml.train' first."
        )
    return joblib.load(model_path)


def evaluate_saved_model():
    """Load the saved model, run evaluation against the test split, and display metrics."""
    print("=" * 60)
    print("   MODEL EVALUATION - HOUSE PRICE PREDICTION")
    print("=" * 60)

    # 1. Load trained model pipeline
    print(f"\n[1/3] Loading saved model from: {MODEL_PATH}")
    model = load_saved_model(MODEL_PATH)
    print("  -> Model loaded successfully.")

    from ml.train import clean_dataset

    # 2. Load dataset and reproduce exact test split
    print(f"\n[2/3] Fetching California Housing dataset and preparing test split...")
    housing = fetch_california_housing(as_frame=True)
    df = housing.frame.copy()
    df = df.rename(columns={"MedHouseVal": TARGET_NAME})
    df_clean = clean_dataset(df)

    X = df_clean[NUMERIC_FEATURES]
    y = df_clean[TARGET_NAME]

    _, X_test, _, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    print(f"  -> Test samples: {len(X_test)}")

    # 3. Predict and compute metrics
    print(f"\n[3/3] Running predictions on test set...")
    predictions = model.predict(X_test)

    r2 = r2_score(y_test, predictions)
    mae = mean_absolute_error(y_test, predictions)
    # Using sqrt(MSE) for universal compatibility
    rmse = np.sqrt(mean_squared_error(y_test, predictions))

    print("\n" + "=" * 45)
    print("HELD-OUT TEST SET EVALUATION RESULTS")
    print("=" * 45)
    print(f"{'Metric':<25} {'Value':>15}")
    print("-" * 45)
    print(f"{'R-squared (R2)':<25} {r2:>15.4f}")
    print(f"{'Mean Absolute Error (MAE)':<25} {mae:>15.4f}")
    print(f"{'Root Mean Sq. Error (RMSE)':<25} {rmse:>15.4f}")
    print("=" * 45)

    # Check metrics.json if it exists
    if METRICS_PATH.exists():
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            saved_meta = json.load(f)
        print(f"\nMetadata from {METRICS_PATH.name}:")
        print(f"  Model Name : {saved_meta.get('model_name')}")
        print(f"  Trained At : {saved_meta.get('trained_at')}")

    return {"r2": r2, "mae": mae, "rmse": rmse}


if __name__ == "__main__":
    evaluate_saved_model()
