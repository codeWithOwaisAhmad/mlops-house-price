"""
Training Pipeline
=================
Orchestrates the end-to-end model training workflow:
    Ingest → Preprocess → Train → Evaluate → Log to MLflow
"""

import logging
import sys
from pathlib import Path

import yaml

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.ingest import load_data, clean_data
from src.data.preprocess import run_preprocessing_pipeline
from src.model.train import train_with_mlflow
from src.model.evaluate import evaluate_full

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def load_config(config_path: str = None) -> dict:
    """Load configuration from YAML file."""
    if config_path is None:
        config_path = PROJECT_ROOT / "config" / "config.yaml"
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def run_training_pipeline(config_path: str = None):
    """
    Execute the complete training pipeline.
    """
    logger.info("=" * 60)
    logger.info("  HOUSE PRICE PREDICTION — TRAINING PIPELINE")
    logger.info("=" * 60)

    # Step 1: Load config
    config = load_config(config_path)
    logger.info("Configuration loaded")

    # Ensure model directory exists
    model_dir = PROJECT_ROOT / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    # Step 2: Ingest data
    logger.info("\n📥 Step 1/5: Data Ingestion")
    data_path = PROJECT_ROOT / config["data"]["raw_path"]
    df = load_data(str(data_path))

    # Step 3: Clean data (drop NA as in notebook)
    logger.info("\n✅ Step 2/5: Data Cleaning")
    df = clean_data(df)

    # Update relative paths to absolute for safe saving
    config["model"]["save_path"] = str(model_dir / "model.pkl")
    config["model"]["scaler_path"] = str(model_dir / "scaler.pkl")
    config["model"]["encoder_path"] = str(model_dir / "encoder.pkl")

    # Step 4: Preprocess
    logger.info("\n⚙️  Step 3/5: Data Preprocessing")
    X_train, X_test, y_train, y_test, scaler, encoders = run_preprocessing_pipeline(df, config)

    # Step 5: Model Training
    logger.info("\n🤖 Step 4/5: Model Training & Evaluation")
    
    # Train the model
    from src.model.train import train_model
    model = train_model(
        X_train, y_train,
        params=config["model"]["params"],
        model_save_path=config["model"]["save_path"]
    )

    # Evaluate the model
    metrics = evaluate_full(model, X_train, y_train, X_test, y_test)

    # Log everything to MLflow
    logger.info("\n📝 Logging to MLflow...")
    import mlflow
    mlflow_config = config.get("mlflow", {})
    mlflow.set_tracking_uri(mlflow_config.get("tracking_uri", "mlruns"))
    mlflow.set_experiment(mlflow_config.get("experiment_name", "house-price-prediction"))

    with mlflow.start_run(run_name="gbr-pipeline"):
        mlflow.log_params(config["model"]["params"])
        mlflow.log_param("n_features", X_train.shape[1])
        mlflow.log_param("n_training_samples", X_train.shape[0])
        mlflow.log_param("n_test_samples", X_test.shape[0])
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(
            model,
            artifact_path="model",
            registered_model_name=mlflow_config.get("registered_model_name")
        )

    logger.info("\n" + "=" * 60)
    logger.info("  ✅ TRAINING PIPELINE COMPLETED SUCCESSFULLY")
    logger.info("=" * 60)
    logger.info(f"  Model saved to: {config['model']['save_path']}")
    logger.info(f"  Test MAE:   ${metrics.get('test_mae', 0):,.2f}")
    logger.info(f"  Test RMSE:  ${metrics.get('test_rmse', 0):,.2f}")
    logger.info(f"  Test R2:    {metrics.get('test_r2', 0):.4f}")

    return model, metrics


if __name__ == "__main__":
    run_training_pipeline()
