"""
Inference Pipeline
==================
Loads saved model artifacts (model, scaler, encoder) and performs predictions.
"""

import logging
import sys
from pathlib import Path
from typing import Dict, List, Union

import yaml

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Needs to be absolute due to custom run context
from src.model.predict import load_model, load_scaler, load_encoders, predict, predict_batch

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def load_config(config_path: str = None) -> dict:
    if config_path is None:
        config_path = PROJECT_ROOT / "config" / "config.yaml"
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def run_inference_pipeline(
    input_data: Union[Dict, List[Dict]],
    config_path: str = None,
) -> Union[Dict, List[Dict]]:
    """
    Run predictions on new house listing data.
    """
    config = load_config(config_path)

    model_path = str(PROJECT_ROOT / config["model"]["save_path"])
    scaler_path = str(PROJECT_ROOT / config["model"]["scaler_path"])
    encoder_path = str(PROJECT_ROOT / config["model"]["encoder_path"])

    model = load_model(model_path)
    scaler = load_scaler(scaler_path)
    encoders = load_encoders(encoder_path)

    if isinstance(input_data, list):
        return predict_batch(model, scaler, encoders, input_data)
    else:
        return predict(model, scaler, encoders, input_data)


if __name__ == "__main__":
    # Example usage
    sample_house = {
        "sqft_living": 2000,
        "bedrooms": 3,
        "bathrooms": 2.25,
        "zipcode": 98125,
    }

    print("\n🔮 Single Prediction:")
    result = run_inference_pipeline(sample_house)
    print(f"   {result}")
