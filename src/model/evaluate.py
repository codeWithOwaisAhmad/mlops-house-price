"""
Model Evaluation Module
=======================
Computes regression metrics: MAE, RMSE, and R2 Score.
"""

import logging
from typing import Dict
import math

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import GradientBoostingRegressor

logger = logging.getLogger(__name__)


def evaluate_model(
    model: GradientBoostingRegressor,
    X: pd.DataFrame,
    y: pd.Series,
    dataset_name: str = "test"
) -> Dict[str, float]:
    """
    Evaluate model performance using MAE, RMSE, R2.
    """
    y_pred = model.predict(X)

    mae = mean_absolute_error(y, y_pred)
    mse = mean_squared_error(y, y_pred)
    rmse = math.sqrt(mse)
    r2 = r2_score(y, y_pred)

    metrics = {
        f"{dataset_name}_mae": mae,
        f"{dataset_name}_rmse": rmse,
        f"{dataset_name}_r2": r2,
    }

    logger.info(f"\n{'=' * 50}")
    logger.info(f"  {dataset_name.upper()} SET METRICS")
    logger.info(f"{'=' * 50}")
    for name, value in metrics.items():
        logger.info(f"  {name}: {value:,.2f}")

    return metrics


def evaluate_full(
    model: GradientBoostingRegressor,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> Dict[str, float]:
    """
    Run full evaluation on both train and test sets.
    """
    logger.info("\n" + "=" * 60)
    logger.info("  FULL MODEL EVALUATION")
    logger.info("=" * 60)

    # Train metrics
    train_metrics = evaluate_model(model, X_train, y_train, "train")

    # Test metrics
    test_metrics = evaluate_model(model, X_test, y_test, "test")

    # Combine all metrics
    all_metrics = {**train_metrics, **test_metrics}

    return all_metrics
