<div align="center">

# 🏠 House Price Prediction MLOps

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/release/python-3100/)
[![MLflow](https://img.shields.io/badge/MLflow-Tracking-green.svg)](https://mlflow.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Serving-009688.svg?logo=fastapi)](https://fastapi.tiangolo.com)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED.svg?logo=docker)](https://www.docker.com/)
[![CI/CD](https://github.com/actions/label/workflows/CI/CD%20Pipeline/main.svg)](#)

*An end-to-end Machine Learning Operations pipeline for predicting house prices using a Gradient Boosting Regressor.*
</div>

## 📖 Overview

This project transforms a static Machine Learning notebook into a production-grade MLOps pipeline. The model predicts house prices based on features like **Square Footage**, **Bedrooms**, **Bathrooms**, and **Zipcode**. It features automated data pipelines, MLflow experiment tracking, and a containerized FastAPI serving layer.

---

## 🏗️ Architecture

```mermaid
graph TD
    %% Define Styles
    classDef data fill:#f9f,stroke:#333,stroke-width:2px;
    classDef process fill:#bbf,stroke:#333,stroke-width:2px;
    classDef model fill:#bfb,stroke:#333,stroke-width:2px;
    classDef serve fill:#fbb,stroke:#333,stroke-width:2px;

    %% Nodes
    A[Raw Data CSV]:::data --> B(Data Ingestion & Cleaning):::process
    B --> C(LabelEncoding & StandardScaler):::process
    C --> D{Train/Test Split}:::process
    
    D -->|Train Data| E[GradientBoostingRegressor]:::model
    D -->|Test Data| F[Model Evaluation: MAE, RMSE]:::model
    
    E --> G[(MLflow Registry)]:::model
    F --> G
    
    G -->|Best Model, Scaler, Encoders| H[FastAPI Service]:::serve
    
    I[Client Request] -->|JSON Input| H
    H -->|Price Prediction USD| I
```

---

## 🚀 Quick Start

### 1. Installation

```bash
# Clone the repository
git clone <your-repo-url>
cd mlops-house-price

# Create a virtual environment & install dependencies
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run the Training Pipeline

Executes data ingestion, scaling, model training, evaluation, and logging to MLflow.

```bash
python pipelines/training_pipeline.py
```

### 3. View MLflow Dashboard

Track model hyperparameters like `n_estimators`, observe metrics (`test_mae`, `test_rmse`, `test_r2`), and manage artifacts.

```bash
mlflow ui
# Open http://localhost:5000 in your browser
```

### 4. Start the Prediction API

Start the FastAPI application which automatically loads the saved model `.pkl` artifacts.

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
# Open http://localhost:8000/docs for the interactive Swagger UI
```

---

## 📡 API Usage

### Single Prediction
Predict the price of a single house listing.

```bash
curl -X 'POST' \
  'http://localhost:8000/predict' \
  -H 'Content-Type: application/json' \
  -d '{
  "sqft_living": 2500,
  "bedrooms": 4,
  "bathrooms": 2.5,
  "zipcode": 98125
}'
```

**Response:**
```json
{
  "price": 632500.25,
  "currency": "USD"
}
```

### Batch Prediction
Process multiple house listings in a single HTTP request (up to 1,000 at once).

```bash
curl -X 'POST' \
  'http://localhost:8000/predict/batch' \
  -H 'Content-Type: application/json' \
  -d '{
  "houses": [
    { "sqft_living": 2500, "bedrooms": 4, "bathrooms": 2.5, "zipcode": 98125 },
    { "sqft_living": 1100, "bedrooms": 2, "bathrooms": 1.0, "zipcode": 98136 }
  ]
}'
```

---

## 🐳 Docker Deployment

The prediction API is completely containerized.

```bash
# Build the specialized image
docker build -t house-price-predictor:latest .

# Run the container mapping to port 8000
docker run -d -p 8000:8000 house-price-predictor:latest
```

---

## 🧪 Testing

The repository comes with a comprehensive `pytest` test suite covering schema validation, preprocessing mathematical checks, and endpoint reliability.

```bash
# Run the entire test suite
python -m pytest tests/ -v
```

---

## 📁 Repository Structure

```text
mlops-house-price/
├── .github/workflows/ci.yml  # GitHub Actions CI/CD Pipeline
├── app/
│   ├── main.py               # FastAPI serving application
│   └── schemas.py            # Pydantic data validation logic
├── config/
│   └── config.yaml           # Centralized configuration (paths, hyperparameters)
├── pipelines/
│   ├── inference_pipeline.py # End-to-End Inference flow
│   └── training_pipeline.py  # Orchestrates End-to-End Training
├── src/
│   ├── data/                 # Data Ingestion & preprocessing (StandardScaler)
│   └── model/                # Model Training (Gradient Boosting) & Evaluation
├── tests/                    # Unit & Integration Tests (pytest)
├── models/                   # Pickled Model Artifacts (model, scaler, encoder)
├── mlruns/                   # Local MLflow Tracking Folder
├── kc_house_data.csv         # Raw Dataset
├── Dockerfile                # Multi-stage container architecture
└── requirements.txt          # Python dependencies
```