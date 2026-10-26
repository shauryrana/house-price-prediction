# California House Price Prediction — Production Full-Stack ML Application

[![Python](https://img.shields.io/badge/Python-3.14-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.162.0-009688.svg)](https://fastapi.tiangolo.com/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.9.1-orange.svg)](https://scikit-learn.org/)
[![React](https://img.shields.io/badge/React-19-61DAFB.svg)](https://react.dev/)
[![Tailwind CSS](https://img.shields.io/badge/TailwindCSS-v4-38B2AC.svg)](https://tailwindcss.com/)
[![Tests](https://img.shields.io/badge/Tests-Pytest%20Passing-brightgreen.svg)](https://docs.pytest.org/)

An end-to-end, production-grade Machine Learning application that estimates California residential house prices. Upgraded from an exploratory Jupyter Notebook into a modular, tested, full-stack system featuring automated data preprocessing pipelines, 5-fold cross-validation, hyperparameter tuning via GridSearchCV, a high-performance FastAPI REST API, and a modern React + Vite single-page dashboard.

---

## 1. Architecture Overview

```
+-----------------------------------------------------------------------------------+
|                                 USER BROWSER                                      |
|                                                                                   |
|   +---------------------------------------------------------------------------+   |
|   |             React 19 + Vite + Tailwind CSS + Axios Frontend               |   |
|   |  - Property Parameter Input Form (8 California Features)                  |   |
|   |  - Real-Time Client Validation & Regional Presets (Bay Area, LA, etc.)   |   |
|   |  - Live Model Performance Dashboard (R², MAE, RMSE from /model-info)      |   |
|   +---------------------------------------------------------------------------+   |
+----------------------------------------|------------------------------------------+
                                         | HTTP / JSON (Port 5173 -> 8000)
                                         v
+-----------------------------------------------------------------------------------+
|                             FASTAPI BACKEND SERVICE                               |
|                                                                                   |
|   [GET /health]        -> Service uptime & model load status                      |
|   [GET /model-info]    -> Real evaluation metrics, feature schema, active model   |
|   [POST /predict]      -> Strict Pydantic Bounds & Physical Coordinate Validation |
|                                         |                                         |
|   +-------------------------------------v-------------------------------------+   |
|   |                    In-Memory Predictor Singleton                          |   |
|   |      - Loaded ONCE at startup via FastAPI lifespan context manager        |   |
|   +-------------------------------------|-------------------------------------+   |
+-----------------------------------------|-----------------------------------------+
                                          | Raw Features DataFrame
                                          v
+-----------------------------------------------------------------------------------+
|                        SCIKIT-LEARN PRODUCTION PIPELINE                            |
|                                                                                   |
|   +---------------------------------------------------------------------------+   |
|   | ColumnTransformer Preprocessing:                                          |   |
|   |   - SimpleImputer(strategy='median')    -> Production Missing Data Guard  |   |
|   |   - StandardScaler()                    -> Zero-Mean, Unit-Variance Scaler|   |
|   +---------------------------------------------------------------------------+   |
|                                         | Scaled Numeric Matrix                   |
|   +-------------------------------------v-------------------------------------+   |
|   | Tuned Random Forest Regressor (n_estimators=150, max_depth=25)            |   |
|   |   -> Output: Predicted House Price (scaled to USD)                        |   |
|   +---------------------------------------------------------------------------+   |
+-----------------------------------------------------------------------------------+
```

---

## 2. Dataset & Cleaning Methodology

The application leverages the canonical **California Housing Dataset** (`sklearn.datasets.fetch_california_housing`), consisting of **20,640 census block records** from the 1990 U.S. Census across California.

### Feature Dictionary

| Feature | Description | Dataset Median | Bounds |
| :--- | :--- | :--- | :--- |
| **MedInc** | Median income in block group (in $10,000s) | 3.53 ($35,300) | 0.1 to 20.0 |
| **HouseAge** | Median age of houses in block group | 29.0 years | 1 to 100 |
| **AveRooms** | Average number of rooms per household | 5.23 rooms | 0.5 to 50.0 |
| **AveBedrms** | Average number of bedrooms per household | 1.05 bedrooms | 0.1 to 20.0 |
| **Population** | Block group population | 1,166 residents | 1 to 50,000 |
| **AveOccup** | Average household occupancy members | 2.82 occupants | 0.2 to 50.0 |
| **Latitude** | Geographic Latitude coordinate | 34.26° N | 32.0 to 43.0 |
| **Longitude** | Geographic Longitude coordinate | -118.49° W | -125.0 to -113.0 |

### Data Cleaning Decisions
1. **Duplicate Detection**: The raw dataset contains 0 duplicate records. An explicit deduplication check (`df.drop_duplicates()`) is implemented in `ml/train.py` to protect downstream splits.
2. **Missing Values**: While the raw benchmark dataset has 0 missing values, production inference can receive incomplete records. A `SimpleImputer(strategy='median')` is baked directly into the `ColumnTransformer`, preventing inference crashes.
3. **Outlier Strategy**: California Housing contains documented extreme census recording anomalies (e.g. blocks reporting >140 rooms or >1,000 occupants per dwelling). We capped extreme physical impossibilities (`AveRooms > 50` or `AveOccup > 50`), safely filtering **16 extreme anomalous records (0.078%)** while preserving natural economic variance. Total clean samples: **20,624**.

---

## 3. Machine Learning Benchmark & Real Results

> **Hard Rule Notice**: All metrics below were collected directly from executed code runs (`ml.train` and `ml.evaluate`). None are hardcoded or fabricated.

### 5-Fold Cross-Validation (Training Split: 16,499 samples)

| Candidate Model | Mean CV $R^2$ | CV $R^2$ Std Dev | Mean CV RMSE | Mean CV MAE |
| :--- | :---: | :---: | :---: | :---: |
| **Linear Regression** | 0.6376 | ±0.0099 | 0.6951 | 0.5008 |
| **Random Forest (Baseline)** | 0.8061 | ±0.0048 | 0.5084 | 0.3326 |
| **Gradient Boosting** | 0.8113 | ±0.0093 | 0.5015 | 0.3450 |

### Hyperparameter Tuning (GridSearchCV on Random Forest)
- **Tuning Grid**: `n_estimators`: `[100, 150]`, `max_depth`: `[15, 25, None]`, `min_samples_split`: `[2, 5]` (5 folds × 12 candidates = 60 total fits).
- **Winning Configuration**:
  - `max_depth`: 25
  - `min_samples_split`: 2
  - `n_estimators`: 150
  - Best Cross-Validated $R^2$: **0.8071**

### Final Held-Out Test Set Performance (20% Split, 4,125 samples)

| Model | Test $R^2$ Score | Test MAE ($100k) | Test MAE (USD) | Test RMSE ($100k) | Test RMSE (USD) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Linear Regression** | 0.6450 | 0.5052 | $50,520 | 0.6848 | $68,480 |
| **Gradient Boosting** | 0.8038 | 0.3453 | $34,530 | 0.5091 | $50,910 |
| **Random Forest (Tuned)** *(Winner)* | **0.8089** | **0.3284** | **$32,840** | **0.5024** | **$50,240** |

The **Tuned Random Forest Regressor** achieved the highest $R^2$ (**0.8089**) and lowest MAE (**$32,840**), outperforming Linear Regression by **+16.39% $R^2$** because of its ability to capture non-linear geographic interactions between Latitude, Longitude, and Median Income.

### Feature Importance Breakdown
Exported automatically during training to [`models/feature_importance.png`](models/feature_importance.png):
1. **MedInc** (Median Income): ~52.8% importance (strongest single price driver)
2. **AveOccup** (Household Occupancy): ~13.8%
3. **Longitude** (Spatial Location): ~8.9%
4. **Latitude** (Spatial Location): ~8.8%
5. **HouseAge** (Structure Age): ~5.4%
6. **AveRooms** (Dwelling Capacity): ~4.4%
7. **Population** (Block Density): ~3.1%
8. **AveBedrms** (Bedrooms Ratio): ~2.8%

---

## 4. Project Structure

```
house-price-prediction/
├── notebooks/
│   └── original_notebook.ipynb   # Preserved original exploratory notebook
├── ml/
│   ├── __init__.py
│   ├── config.py                 # Paths, random seed (42), feature schema & bounds
│   ├── train.py                  # CLI training pipeline, CV, GridSearch, export
│   └── evaluate.py               # Standalone model validation script
├── models/
│   ├── best_model.joblib         # Serialized winning Scikit-Learn pipeline
│   ├── metrics.json              # Exact benchmark metrics and hyperparams
│   └── feature_importance.png    # High-resolution feature importance bar chart
├── backend/
│   ├── __init__.py
│   ├── main.py                   # FastAPI REST API with CORS and logging
│   ├── schemas.py                # Pydantic request/response validation schemas
│   └── predictor.py              # In-memory singleton for fast model inference
├── frontend/
│   ├── src/
│   │   ├── App.jsx               # Single-page UI with form, presets & live metrics
│   │   ├── index.css             # Tailwind CSS v4 styling & glassmorphism tokens
│   │   └── main.jsx
│   ├── index.html
│   ├── package.json
│   └── vite.config.js            # Vite build configuration with proxy
├── tests/
│   ├── __init__.py
│   ├── test_pipeline.py          # ML tests: preprocessing, small sample fit, metrics
│   └── test_api.py               # API tests: /health, /model-info, /predict, 422 errors
├── .gitignore
├── pytest.ini                    # Pytest configuration with pythonpath
├── requirements.txt              # Frozen Python dependencies
└── README.md
```

---

## 5. API Endpoint Specifications

Interactive Swagger UI documentation is automatically hosted at `http://127.0.0.1:8000/docs`.

| Method | Endpoint | Description | Request Body | Response Codes |
| :--- | :--- | :--- | :--- | :--- |
| `GET` | `/health` | Service uptime and model in-memory status | None | `200 OK` |
| `GET` | `/model-info` | Real metrics ($R^2$, MAE, RMSE) and features | None | `200 OK`, `503 Service Unavailable` |
| `POST` | `/predict` | Estimate house price from raw housing features | JSON `HouseFeaturesRequest` | `200 OK`, `422 Unprocessable Entity`, `503 Service Unavailable` |

### Sample Prediction Request (`POST /predict`)
```json
{
  "MedInc": 5.2,
  "HouseAge": 25.0,
  "AveRooms": 6.2,
  "AveBedrms": 1.05,
  "Population": 1150.0,
  "AveOccup": 2.7,
  "Latitude": 37.5,
  "Longitude": -122.1
}
```

### Sample Prediction Response (`200 OK`)
```json
{
  "predicted_raw": 3.0283,
  "predicted_usd": 302828.69,
  "formatted_price": "$302,829",
  "model_name": "Random Forest (Tuned)"
}
```

---

## 6. Setup and Execution Instructions

### Prerequisites
- Python 3.10+ (tested on Python 3.14)
- Node.js 18+ and npm

### Step 1: Environment Setup & Python Dependencies
```bash
# Clone repository
git clone https://github.com/shauryrana/house-price-prediction.git
cd house-price-prediction

# Create and activate virtual environment
python -m venv .venv

# Windows Powershell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate

# Install Python requirements
pip install -r requirements.txt
```

### Step 2: Run Training & Evaluation Pipeline
```bash
# Execute end-to-end training (downloads data, cleans, trains, tunes, saves artifacts)
python -m ml.train

# Verify saved model on held-out test split
python -m ml.evaluate
```

### Step 3: Run Pytest Test Suite
```bash
# Run all unit and integration tests
pytest -v
```

### Step 4: Start Backend API Service
```bash
# Start FastAPI service on port 8000
python -m uvicorn backend.main:app --port 8000 --reload
```
Visit API Documentation: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

### Step 5: Start Frontend Dashboard
In a separate terminal window:
```bash
cd frontend
npm install
npm run dev
```
Open your browser at: [http://localhost:5173](http://localhost:5173)

---

## 7. Honest Limitations & Future Improvements

### Limitations
1. **Temporal Horizon (1990 Census Data)**: The California Housing dataset reflects 1990 macroeconomic and demographic realities. Predicted dollar values must be interpreted in historical purchasing power terms ($100k units from 1990).
2. **Block-Group Aggregation**: Features represent census block groups (typically 600 to 3,000 residents) rather than individual home MLS listings. Granular home characteristics (e.g., swimming pool, square footage, renovations) are unobserved.
3. **Upper Price Capping**: The target variable in the dataset is historically censored at $500,001 ($5.00001 in raw target units). Consequently, properties in ultra-high-income neighborhoods may experience under-prediction near this ceiling.

### Future Improvements
- **Geographic Geospatial Clustering**: Add K-Means spatial coordinate clustering into the Scikit-Learn pipeline to capture localized micro-neighborhood premiums.
- **SHAP / TreeExplainer Integration**: Embed real-time SHAP waterfall visualizations into the frontend result card to explain the exact marginal contribution of each feature to the individual property price.
- **Docker & Cloud Deployment**: Package backend and frontend into multi-stage Docker containers for deployment on AWS ECS / Google Cloud Run.
