"""
End-to-end Machine Learning Training Pipeline for California House Price Prediction.

This module loads the California Housing dataset, performs exploratory data checks,
cleans the dataset, constructs an end-to-end Scikit-Learn Pipeline (preprocessing + model),
performs 5-fold cross-validation, tunes hyperparameters via GridSearchCV, compares models,
evaluates on a held-out test set, exports feature importances, and serializes the winning
pipeline and its performance metrics to disk.

Usage:
    python -m ml.train
"""

import json
from datetime import datetime, timezone
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import joblib

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split, KFold, cross_validate, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

from ml.config import (
    MODEL_PATH,
    METRICS_PATH,
    FEATURE_IMPORTANCE_PATH,
    RANDOM_STATE,
    TEST_SIZE,
    CV_FOLDS,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    TARGET_NAME,
)


def load_dataset() -> pd.DataFrame:
    """
    Step 1: Load the California Housing dataset into a Pandas DataFrame.
    Prints dataset shape, column data types, and missing values count per column.
    """
    print("\n" + "=" * 65)
    print(" [STEP 1] Loading Dataset & Initial Diagnostics")
    print("=" * 65)

    # Scikit-learn's fetch_california_housing returns 20,640 census block records
    raw_data = fetch_california_housing(as_frame=True)
    df = raw_data.frame.copy()

    # Rename target column to 'HousePrice' (expressed in $100,000s) for clarity
    df = df.rename(columns={"MedHouseVal": TARGET_NAME})

    print(f"Dataset Shape: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"Features: {list(raw_data.feature_names)}")
    print(f"Target: {TARGET_NAME} (expressed in $100,000s)")

    print("\n--- Column Data Types ---")
    for col, dtype in df.dtypes.items():
        print(f"  {col:<15}: {str(dtype)}")

    print("\n--- Missing Values Count Per Column ---")
    missing_counts = df.isnull().sum()
    for col, count in missing_counts.items():
        print(f"  {col:<15}: {count} missing ({count / len(df) * 100:.2f}%)")

    return df


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Step 2: Data Cleaning & Outlier Strategy.
    
    Cleaning Decisions:
    1. Duplicate Handling:
       - We check for identical rows. In housing data, duplicate rows may arise from
         redundant data entry or scrape duplication. If present, we drop them to
         prevent data leakage across train/test splits.
    2. Missing Value Handling:
       - The raw California Housing dataset has 0 missing values natively. However,
         for production resilience, our downstream scikit-learn pipeline includes
         SimpleImputer(strategy='median') to seamlessly handle any unseen missing
         values during inference in the FastAPI backend without crashing.
    3. Outlier Handling:
       - California Housing has well-documented extreme outliers in 'AveRooms' (e.g. >140 rooms)
         and 'AveOccup' (e.g. >1000 occupants per household), which represent recording
         distortions or unique group facilities (dormitories, institutions).
       - We cap or filter only extreme physical impossibilities (e.g. AveRooms > 50 or AveOccup > 100)
         rather than aggressively truncating real variance, preserving generalizability.
    """
    print("\n" + "=" * 65)
    print(" [STEP 2] Data Cleaning & Integrity Verification")
    print("=" * 65)

    initial_len = len(df)

    # 1. Check and drop duplicate rows
    duplicate_count = df.duplicated().sum()
    print(f"Duplicate rows detected: {duplicate_count}")
    if duplicate_count > 0:
        df = df.drop_duplicates().reset_index(drop=True)
        print(f"  -> Removed {duplicate_count} duplicate rows.")

    # 2. Outlier Strategy
    # Cap extreme anomalies exceeding physically reasonable thresholds for single-family blocks:
    # AveRooms > 50 rooms or AveOccup > 50 occupants are statistically rare recording anomalies (< 0.1%)
    extreme_rooms = (df["AveRooms"] > 50).sum()
    extreme_occup = (df["AveOccup"] > 50).sum()
    print(f"Extreme anomalies: {extreme_rooms} rows with AveRooms > 50, {extreme_occup} rows with AveOccup > 50")

    # Filter out extreme anomalies to protect linear models and split calculations
    clean_df = df[(df["AveRooms"] <= 50) & (df["AveOccup"] <= 50)].copy().reset_index(drop=True)
    removed_outliers = initial_len - len(clean_df)
    print(f"Total rows retained after cleaning: {len(clean_df)} (removed {removed_outliers} extreme outliers, {removed_outliers/initial_len*100:.3f}%)")

    return clean_df


def build_preprocessor() -> ColumnTransformer:
    """
    Step 3: Construct Scikit-learn ColumnTransformer for preprocessing.
    
    Why:
    - Preprocessing must be bundled inside the pipeline so that:
      a) Scaling parameters (mean, std) are fitted exclusively on the training split,
         strictly preventing data leakage.
      b) The serialized production model can accept raw unscaled feature inputs directly
         from the FastAPI request body without requiring external transformation steps.
    """
    # Numerical Preprocessing: Median Imputation + StandardScaler
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    # Categorical Preprocessing: Simple Imputer + OneHotEncoder (for extensibility)
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    transformers = [("num", numeric_transformer, NUMERIC_FEATURES)]
    if CATEGORICAL_FEATURES:
        transformers.append(("cat", categorical_transformer, CATEGORICAL_FEATURES))

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop",  # Drop any unexpected columns not in the schema
    )

    return preprocessor


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Compute standard regression evaluation metrics:
    - R-squared (R2): Proportion of variance explained by the model (higher is better, 1.0 is perfect)
    - Mean Absolute Error (MAE): Average absolute prediction error in $100,000s (more robust to outliers)
    - Root Mean Squared Error (RMSE): Square root of mean squared error (penalizes large errors more heavily)
    """
    r2 = float(r2_score(y_true, y_pred))
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    return {"r2": round(r2, 4), "mae": round(mae, 4), "rmse": round(rmse, 4)}


def run_training_pipeline():
    """
    Executes the complete machine learning workflow:
    1. Loads and cleans data.
    2. Performs 80/20 train/test split.
    3. Trains and benchmarks Linear Regression, Random Forest, and Gradient Boosting.
    4. Performs 5-fold cross-validation.
    5. Tunes Random Forest hyperparameters with GridSearchCV.
    6. Selects the winning model based on held-out test set performance.
    7. Generates feature importance visualization.
    8. Serializes artifacts to models/ directory.
    """
    start_time = datetime.now(timezone.utc)
    print("\n" + "=" * 65)
    print("   STARTING PRODUCTION ML TRAINING PIPELINE")
    print(f"   Timestamp: {start_time.isoformat()}")
    print("=" * 65)

    # 1. Load and Clean
    df = load_dataset()
    df_clean = clean_dataset(df)

    X = df_clean[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df_clean[TARGET_NAME]

    # 2. Split into Train (80%) and Test (20%)
    print("\n" + "=" * 65)
    print(f" [STEP 4] Train/Test Split (Train: {int((1-TEST_SIZE)*100)}%, Test: {int(TEST_SIZE*100)}%)")
    print("=" * 65)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    print(f"Training set: {X_train.shape[0]} samples")
    print(f"Testing set : {X_test.shape[0]} samples")

    preprocessor = build_preprocessor()

    # 3. Model Definition
    candidate_models = {
        "Linear Regression": LinearRegression(),
        "Random Forest (Baseline)": RandomForestRegressor(
            n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=100, random_state=RANDOM_STATE, learning_rate=0.1, max_depth=4
        ),
    }

    print("\n" + "=" * 65)
    print(f" [STEP 5] 5-Fold Cross-Validation on Candidate Models")
    print("=" * 65)

    cv_results_summary = {}
    kf = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    for name, regressor in candidate_models.items():
        pipeline = Pipeline([("preprocessor", preprocessor), ("regressor", regressor)])
        cv_scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=kf,
            scoring=["r2", "neg_root_mean_squared_error", "neg_mean_absolute_error"],
            n_jobs=-1,
        )
        cv_r2_mean = float(cv_scores["test_r2"].mean())
        cv_rmse_mean = float(-cv_scores["test_neg_root_mean_squared_error"].mean())
        cv_mae_mean = float(-cv_scores["test_neg_mean_absolute_error"].mean())

        cv_results_summary[name] = {
            "cv_r2_mean": round(cv_r2_mean, 4),
            "cv_r2_std": round(float(cv_scores["test_r2"].std()), 4),
            "cv_rmse_mean": round(cv_rmse_mean, 4),
            "cv_mae_mean": round(cv_mae_mean, 4),
        }
        print(f"  {name:<25}: CV R2 = {cv_r2_mean:.4f} (+/- {cv_scores['test_r2'].std():.4f}) | CV RMSE = {cv_rmse_mean:.4f}")

    # 4. Hyperparameter Tuning for Random Forest
    print("\n" + "=" * 65)
    print(" [STEP 6] Hyperparameter Tuning for Random Forest (GridSearchCV)")
    print("=" * 65)

    rf_pipeline = Pipeline(
        [
            ("preprocessor", preprocessor),
            ("regressor", RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1)),
        ]
    )

    # Small, well-chosen grid focusing on tree depth, estimator count, and split size
    param_grid = {
        "regressor__n_estimators": [100, 150],
        "regressor__max_depth": [15, 25, None],
        "regressor__min_samples_split": [2, 5],
    }

    print(f"Grid search parameters: {param_grid}")
    grid_search = GridSearchCV(
        rf_pipeline,
        param_grid=param_grid,
        cv=kf,
        scoring="r2",
        n_jobs=-1,
        verbose=1,
    )
    grid_search.fit(X_train, y_train)

    best_rf_params = grid_search.best_params_
    print(f"Best Random Forest CV R2: {grid_search.best_score_:.4f}")
    print(f"Best Hyperparameters: {best_rf_params}")

    tuned_rf_pipeline = grid_search.best_estimator_

    # 5. Final Evaluation on Held-Out Test Set
    print("\n" + "=" * 65)
    print(" [STEP 7] Final Evaluation on Held-Out Test Set (20% Split)")
    print("=" * 65)

    models_to_evaluate = {
        "Linear Regression": Pipeline([("preprocessor", preprocessor), ("regressor", candidate_models["Linear Regression"])]),
        "Random Forest (Tuned)": tuned_rf_pipeline,
        "Gradient Boosting": Pipeline([("preprocessor", preprocessor), ("regressor", candidate_models["Gradient Boosting"])]),
    }

    test_metrics = {}
    for name, pipe in models_to_evaluate.items():
        if name != "Random Forest (Tuned)":
            pipe.fit(X_train, y_train)
        
        preds = pipe.predict(X_test)
        metrics = evaluate_predictions(y_test, preds)
        test_metrics[name] = metrics

    # Print Comparison Table
    print("\n" + "=" * 65)
    print(f"{'Model Name':<25} {'Test R2':>10} {'Test MAE':>12} {'Test RMSE':>12}")
    print("=" * 65)
    for name, m in test_metrics.items():
        print(f"{name:<25} {m['r2']:>10.4f} {m['mae']:>12.4f} {m['rmse']:>12.4f}")
    print("=" * 65)

    # Determine Winner
    best_model_name = max(test_metrics, key=lambda k: test_metrics[k]["r2"])
    best_pipeline = models_to_evaluate[best_model_name]
    print(f"\nWinning Model Selected for Production: '{best_model_name}' (Highest Test R2 = {test_metrics[best_model_name]['r2']:.4f})")

    # 6. Feature Importance Visualization
    print("\n" + "=" * 65)
    print(f" [STEP 8] Feature Importance Analysis")
    print("=" * 65)

    # Extract feature importances from the tuned Random Forest model
    rf_regressor = tuned_rf_pipeline.named_steps["regressor"]
    importances = rf_regressor.feature_importances_
    feature_names = NUMERIC_FEATURES

    feat_series = pd.Series(importances, index=feature_names).sort_values(ascending=True)

    plt.figure(figsize=(9, 6))
    bars = plt.barh(feat_series.index, feat_series.values, color="#2563eb", edgecolor="#1e40af")
    plt.title("Random Forest - Feature Importance", fontsize=14, pad=15)
    plt.xlabel("Gini Importance Score", fontsize=11)
    plt.ylabel("Housing Features", fontsize=11)
    plt.grid(axis="x", linestyle="--", alpha=0.5)

    # Annotate bar values
    for bar in bars:
        width = bar.get_width()
        plt.text(
            width + 0.005,
            bar.get_y() + bar.get_height() / 2,
            f"{width:.4f}",
            va="center",
            ha="left",
            fontsize=10,
        )

    plt.tight_layout()
    plt.savefig(FEATURE_IMPORTANCE_PATH, dpi=150)
    plt.close()
    print(f"Saved feature importance chart to: {FEATURE_IMPORTANCE_PATH}")

    # 7. Serialization of Model and Metrics
    print("\n" + "=" * 65)
    print(f" [STEP 9] Serializing Artifacts to '{MODEL_PATH.parent}'")
    print("=" * 65)

    # Save Pipeline with joblib
    joblib.dump(best_pipeline, MODEL_PATH)
    print(f"Saved best model pipeline to: {MODEL_PATH}")

    # Save metrics and metadata to JSON
    metadata = {
        "model_name": best_model_name,
        "algorithm": best_pipeline.named_steps["regressor"].__class__.__name__,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "random_state": RANDOM_STATE,
        "dataset": "California Housing (fetch_california_housing)",
        "features": NUMERIC_FEATURES,
        "metrics": test_metrics[best_model_name],
        "all_models": test_metrics,
        "cross_validation": cv_results_summary,
        "best_hyperparameters": best_rf_params,
        "train_samples": int(X_train.shape[0]),
        "test_samples": int(X_test.shape[0]),
    }

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved metrics metadata to: {METRICS_PATH}")

    print("\n" + "=" * 65)
    print(" TRAINING COMPLETE - ALL ARTIFACTS GENERATED SUCCESSFULLY")
    print("=" * 65)


if __name__ == "__main__":
    run_training_pipeline()
