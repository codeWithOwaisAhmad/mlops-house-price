"""
Model Training Module
=====================
Trains a GradientBoostingRegressor with MLflow experiment tracking.
"""

import logging
from typing import Optional
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

logger = logging.getLogger(__name__)


def train_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    params: dict,
    model_save_path: Optional[str] = None
) -> GradientBoostingRegressor:
    """
    Train a GradientBoostingRegressor model.
    """
    logger.info("=" * 50)
    logger.info("Starting model training")
    logger.info("=" * 50)
    logger.info(f"Training data shape: {X_train.shape}")
    logger.info(f"Parameters: {params}")

    model = GradientBoostingRegressor(**params)
    model.fit(X_train, y_train)

    logger.info("Model training completed")

    if model_save_path:
        Path(model_save_path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, model_save_path)
        logger.info(f"Model saved to {model_save_path}")

    return model


def train_with_mlflow(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    params: dict,
    config: dict,
    metrics: Optional[dict] = None,
    model_save_path: Optional[str] = None
) -> GradientBoostingRegressor:
    """
    Train a GradientBoostingRegressor with MLflow tracking.
    Logs parameters, metrics, model artifact, and feature names.
    """
    mlflow_config = config.get("mlflow", {})

    # Set tracking URI
    tracking_uri = mlflow_config.get("tracking_uri", "mlruns")
    mlflow.set_tracking_uri(tracking_uri)

    # Set experiment
    experiment_name = mlflow_config.get("experiment_name", "house-price-prediction")
    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name="gbr-training") as run:
        logger.info(f"MLflow Run ID: {run.info.run_id}")

        # Log parameters
        mlflow.log_params(params)
        mlflow.log_param("n_features", X_train.shape[1])
        mlflow.log_param("n_training_samples", X_train.shape[0])
        mlflow.log_param("feature_names", list(X_train.columns))

        # Train model
        model = train_model(X_train, y_train, params, model_save_path)

        # Log metrics if provided
        if metrics:
            mlflow.log_metrics(metrics)

        # Log model artifact
        mlflow.sklearn.log_model(
            model,
            artifact_path="model",
            registered_model_name=mlflow_config.get("registered_model_name")
        )

        logger.info(f"MLflow experiment '{experiment_name}' logged successfully")

    return model
