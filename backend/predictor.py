"""
Predictor singleton for loading and serving predictions from the saved ML model pipeline.
Ensures the model is loaded once into memory at application startup, avoiding disk I/O per request.
"""

import json
import logging
from pathlib import Path
from typing import Dict, Any, Optional
import joblib
import pandas as pd
from fastapi import HTTPException, status

from ml.config import MODEL_PATH, METRICS_PATH, NUMERIC_FEATURES, FEATURE_METADATA

logger = logging.getLogger("house_prediction.predictor")


class HousePricePredictor:
    """Manages the in-memory life cycle of the machine learning model."""

    def __init__(self, model_path: Path = MODEL_PATH, metrics_path: Path = METRICS_PATH):
        self.model_path = model_path
        self.metrics_path = metrics_path
        self.model = None
        self.metrics = None

    def load(self) -> bool:
        """
        Loads the trained Scikit-learn Pipeline and metrics metadata from disk.
        Returns True if loaded successfully, False if model artifact does not exist.
        """
        if not self.model_path.exists():
            logger.warning(f"Model file not found at {self.model_path}")
            self.model = None
            return False

        try:
            logger.info(f"Loading model pipeline from {self.model_path}...")
            self.model = joblib.load(self.model_path)
            logger.info("Model pipeline loaded successfully.")

            if self.metrics_path.exists():
                with open(self.metrics_path, "r", encoding="utf-8") as f:
                    self.metrics = json.load(f)
                logger.info(f"Loaded model metrics from {self.metrics_path}.")
            else:
                logger.warning(f"Metrics file not found at {self.metrics_path}.")
                self.metrics = None

            return True
        except Exception as e:
            logger.error(f"Failed to load model: {str(e)}", exc_info=True)
            self.model = None
            return False

    @property
    def is_loaded(self) -> bool:
        """Check whether the model pipeline is loaded and ready for inference."""
        return self.model is not None

    def predict(self, feature_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Runs inference on the provided raw house features dictionary.
        Returns a dictionary with raw prediction, USD converted price, and formatted string.
        Raises HTTP 503 if the model file is not available.
        """
        if not self.is_loaded:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Model file is not loaded or missing. Please run 'python -m ml.train' to build the model.",
            )

        # Convert dictionary into Pandas DataFrame with correct column ordering
        # This matches the schema expected by the scikit-learn ColumnTransformer
        input_df = pd.DataFrame([feature_data])[NUMERIC_FEATURES]

        try:
            raw_prediction = float(self.model.predict(input_df)[0])

            # In the California housing dataset, the target is median house value in $100,000s
            # Safeguard: house prices are physically non-negative
            raw_prediction = max(0.14999, raw_prediction)  # Min in dataset is ~$15k
            usd_price = round(raw_prediction * 100_000, 2)
            formatted_price = f"${usd_price:,.0f}"

            model_name = (
                self.metrics.get("model_name", "Random Forest Regressor")
                if self.metrics
                else "Scikit-Learn Pipeline"
            )

            return {
                "predicted_raw": round(raw_prediction, 4),
                "predicted_usd": usd_price,
                "formatted_price": formatted_price,
                "model_name": model_name,
            }
        except Exception as e:
            logger.error(f"Inference error: {str(e)}", exc_info=True)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Inference computation error: {str(e)}",
            )

    def get_info(self) -> Dict[str, Any]:
        """Returns model info, feature lists, and real evaluation metrics."""
        if not self.metrics_path.exists():
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Model metadata/metrics file is missing. Please run 'python -m ml.train'.",
            )

        with open(self.metrics_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        data["feature_metadata"] = FEATURE_METADATA
        return data


# Global predictor instance
predictor = HousePricePredictor()
