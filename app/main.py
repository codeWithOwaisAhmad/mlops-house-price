import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import yaml
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    HealthCheckResponse,
    HouseFeatures,
    ModelInfoResponse,
    PredictionResponse,
)
from pipelines.inference_pipeline import run_inference_pipeline
from src.model.predict import load_encoders, load_model, load_scaler

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Global variables for model artifacts
app_state = {
    "model": None,
    "scaler": None,
    "encoders": None,
    "config": None,
    "features": []
}

def load_app_config():
    """Load config file."""
    config_path = PROJECT_ROOT / "config" / "config.yaml"
    try:
        with open(config_path, "r") as f:
            return yaml.safe_load(f)
    except FileNotFoundError:
        logger.error(f"Config file not found at {config_path}")
        return None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan context manager for Startup and Shutdown events.
    Loads the model artifacts into memory on startup.
    """
    logger.info("Starting up FastAPI application...")
    
    config = load_app_config()
    if config:
        app_state["config"] = config
        app_state["features"] = config["data"]["features"]
        
        # Load artifacts
        try:
            model_path = PROJECT_ROOT / config["model"]["save_path"]
            scaler_path = PROJECT_ROOT / config["model"]["scaler_path"]
            encoder_path = PROJECT_ROOT / config["model"]["encoder_path"]
            
            if model_path.exists() and scaler_path.exists() and encoder_path.exists():
                app_state["model"] = load_model(str(model_path))
                app_state["scaler"] = load_scaler(str(scaler_path))
                app_state["encoders"] = load_encoders(str(encoder_path))
                logger.info("✅ All model artifacts loaded successfully")
            else:
                logger.warning("⚠️ Model artifacts not found. Please run the training pipeline first.")
        except Exception as e:
            logger.error(f"❌ Error loading model artifacts: {e}")
    
    yield
    
    logger.info("Shutting down FastAPI application...")
    # Clean up resources if needed
    app_state.clear()


# Initialize FastAPI app
config = load_app_config()
api_config = config.get("api", {}) if config else {}

app = FastAPI(
    title=api_config.get("title", "House Price Prediction API"),
    description="MLOps API for House Price Prediction",
    version=api_config.get("version", "1.0.0"),
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, replace with specific origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/", tags=["Root"])
async def root():
    """Root endpoint verifying API is running."""
    return {"message": "Welcome to the House Price Prediction API"}

@app.get("/health", response_model=HealthCheckResponse, tags=["System"])
async def health_check():
    """Health check endpoint."""
    return HealthCheckResponse(
        status="active",
        version=app.version
    )

@app.get("/model/info", response_model=ModelInfoResponse, tags=["System"])
async def model_info():
    """Return model status and expected features."""
    return ModelInfoResponse(
        model_name=app_state["config"]["model"]["name"] if app_state["config"] else "Unknown",
        features_required=app_state["features"],
        model_loaded=app_state["model"] is not None
    )

@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict_single(house: HouseFeatures):
    """
    Make a single house price prediction.
    """
    if app_state["model"] is None:
        raise HTTPException(status_code=503, detail="Model is not loaded. Try running the training pipeline first.")
        
    try:
        # Convert Pydantic object to dict
        data_dict = house.model_dump()
        
        # Use full pipeline directly for single prediction
        result = run_inference_pipeline(data_dict)
        return PredictionResponse(**result)
        
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Prediction"])
async def predict_batch_endpoint(request: BatchPredictionRequest):
    """
    Make batch predictions for multiple houses.
    """
    if app_state["model"] is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")
        
    try:
        # Extract list of dicts
        data_list = [h.model_dump() for h in request.houses]
        
        # Run batch prediction
        results = run_inference_pipeline(data_list)
        
        return BatchPredictionResponse(
            predictions=[PredictionResponse(**r) for r in results]
        )
        
    except Exception as e:
        logger.error(f"Batch prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    # Allow running directly for development
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )
