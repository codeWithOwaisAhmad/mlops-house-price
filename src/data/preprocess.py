"""
Data Preprocessing Module
=========================
Handles feature selection, encoding, scaling, and train/test splitting.
"""

import logging
from typing import Tuple, List, Optional

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder

logger = logging.getLogger(__name__)


def select_features(
    df: pd.DataFrame,
    features: List[str],
    target_column: str
) -> Tuple[pd.DataFrame, pd.Series]:
    """Select desired features and target variable."""
    # Ensure columns exist
    missing_cols = set(features + [target_column]) - set(df.columns)
    if missing_cols:
         raise ValueError(f"Missing required columns in dataset: {missing_cols}")

    X = df[features].copy()
    y = df[target_column].copy()
    logger.info(f"Selected features: {features}")
    return X, y


def encode_features(
    X: pd.DataFrame,
    categorical_columns: List[str],
    encoder_save_path: Optional[str] = None
) -> Tuple[pd.DataFrame, dict]:
    """
    Encode categorical features using LabelEncoder.
    Returns identically sized DataFrame with encoded values and the encoders.
    """
    encoders = {}
    X_encoded = X.copy()
    
    for col in categorical_columns:
        if col in X_encoded.columns:
            le = LabelEncoder()
            X_encoded[col] = le.fit_transform(X_encoded[col])
            encoders[col] = le
            logger.info(f"Label encoded categorical column '{col}'")
            
    if encoder_save_path and encoders:
        joblib.dump(encoders, encoder_save_path)
        logger.info(f"Encoders saved to {encoder_save_path}")
        
    return X_encoded, encoders


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split data into training and testing sets."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    logger.info(
        f"Split data: train={len(X_train)} samples, test={len(X_test)} samples "
        f"(test_size={test_size})"
    )
    return X_train, X_test, y_train, y_test


def scale_features(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    scaler_path: Optional[str] = None
) -> Tuple[pd.DataFrame, pd.DataFrame, StandardScaler]:
    """
    Scale all features using StandardScaler.
    Fits on train, transforms train and test.
    """
    scaler = StandardScaler()
    
    # Scale all features as per the notebook implementation
    columns = X_train.columns
    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()
    
    X_train_scaled[columns] = scaler.fit_transform(X_train[columns])
    X_test_scaled[columns] = scaler.transform(X_test[columns])
    
    logger.info("Standard scaling applied to all features.")

    if scaler_path:
        joblib.dump(scaler, scaler_path)
        logger.info(f"Scaler saved to {scaler_path}")

    return X_train_scaled, X_test_scaled, scaler


def run_preprocessing_pipeline(
    df: pd.DataFrame,
    config: dict
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, StandardScaler, dict]:
    """
    Run the full preprocessing pipeline.
    """
    logger.info("=" * 50)
    logger.info("Starting preprocessing pipeline")
    logger.info("=" * 50)

    # 1. Feature selection
    X, y = select_features(
        df, 
        features=config["data"]["features"], 
        target_column=config["data"]["target_column"]
    )

    # 2. Encode features
    encoder_path = config["model"].get("encoder_path")
    X, encoders = encode_features(
        X, 
        categorical_columns=config["data"]["categorical_columns"],
        encoder_save_path=encoder_path
    )

    # 3. Train/test split
    X_train, X_test, y_train, y_test = split_data(
        X, y,
        test_size=config["split"]["test_size"],
        random_state=config["split"]["random_state"]
    )

    # 4. Scale features
    scaler_path = config["model"].get("scaler_path")
    X_train, X_test, scaler = scale_features(
        X_train, X_test,
        scaler_path=scaler_path
    )

    logger.info("Preprocessing pipeline completed")
    
    return X_train, X_test, y_train, y_test, scaler, encoders
