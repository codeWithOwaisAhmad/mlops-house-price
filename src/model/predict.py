"""
Prediction Module
=================
Loads a saved model, scaler, and encoders to run inference on new data.
"""

import logging
from typing import Dict, List, Union
from pathlib import Path

import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingRegressor

logger = logging.getLogger(__name__)

# Feature configuration as defined in config
FEATURE_ORDER = ["sqft_living", "bedrooms", "bathrooms", "zipcode"]

def load_artifact(artifact_path: str, name: str):
    """Load a given artifact from disk."""
    if not Path(artifact_path).exists():
        raise FileNotFoundError(f"{name} not found: {artifact_path}")
    artifact = joblib.load(artifact_path)
    logger.info(f"{name} loaded from {artifact_path}")
    return artifact

def load_model(model_path: str) -> GradientBoostingRegressor:
    return load_artifact(model_path, "Model")

def load_scaler(scaler_path: str) -> StandardScaler:
    return load_artifact(scaler_path, "Scaler")

def load_encoders(encoder_path: str) -> dict:
    return load_artifact(encoder_path, "Encoders")


def preprocess_input(
    data: Dict[str, Union[str, int, float]],
    scaler: StandardScaler,
    encoders: dict
) -> pd.DataFrame:
    """
    Preprocess a single house data input for prediction.
    """
    # Extract the features
    row = {
        "sqft_living": float(data["sqft_living"]),
        "bedrooms": int(data["bedrooms"]),
        "bathrooms": float(data["bathrooms"]),
        "zipcode": int(data["zipcode"]),
    }

    df = pd.DataFrame([row])[FEATURE_ORDER]

    # Apply saved LabelEncoder for zipcode if available
    if "zipcode" in encoders and "zipcode" in df.columns:
        # Handle unseen labels by setting to a known class (or default 0/mean) 
        # For simplicity, if unseen, this will throw an error by default
        # But we can try/except. Let's just use transform directly.
        try:
            df["zipcode"] = encoders["zipcode"].transform(df["zipcode"])
        except ValueError:
            logger.warning(f"Unseen zipcode {df['zipcode'].iloc[0]}. Using a fallback value 0")
            df["zipcode"] = 0

    # Scale elements using the saved StandardScaler
    df[FEATURE_ORDER] = scaler.transform(df[FEATURE_ORDER])

    return df


def predict(
    model: GradientBoostingRegressor,
    scaler: StandardScaler,
    encoders: dict,
    data: Dict[str, Union[str, int, float]]
) -> Dict:
    """
    Make a house price prediction for a single listing.
    """
    X = preprocess_input(data, scaler, encoders)
    prediction = float(model.predict(X)[0])

    result = {
        "price": round(prediction, 2),
        "currency": "USD"
    }

    logger.info(f"Prediction: {result}")
    return result


def predict_batch(
    model: GradientBoostingRegressor,
    scaler: StandardScaler,
    encoders: dict,
    data_list: List[Dict]
) -> List[Dict]:
    """
    Make predictions for multiple listings.
    """
    results = [predict(model, scaler, encoders, data) for data in data_list]
    logger.info(f"Batch prediction completed for {len(results)} houses")
    return results
