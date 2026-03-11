from typing import List, Optional
from pydantic import BaseModel, ConfigDict, Field

class HouseFeatures(BaseModel):
    """
    Pydantic model representing the input features required for house price prediction.
    Corresponds to the features used during model training.
    """
    sqft_living: float = Field(
        ...,
        description="Square footage of the living space",
        example=2000.0,
        gt=0
    )
    bedrooms: int = Field(
        ...,
        description="Number of bedrooms in the house",
        example=3,
        ge=0
    )
    bathrooms: float = Field(
        ...,
        description="Number of bathrooms in the house",
        example=2.25,
        ge=0.0
    )
    zipcode: int = Field(
        ...,
        description="ZIP code of the house location",
        example=98125,
        gt=0
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "sqft_living": 2570,
                "bedrooms": 3,
                "bathrooms": 2.25,
                "zipcode": 98125
            }
        }
    )

class PredictionResponse(BaseModel):
    """
    Response model for single prediction.
    """
    price: float = Field(..., description="Predicted house price")
    currency: str = Field(default="USD", description="Currency of the predicted price")

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "price": 525000.0,
                "currency": "USD"
            }
        }
    )

class BatchPredictionRequest(BaseModel):
    """
    Request model for batch predictions.
    """
    houses: List[HouseFeatures] = Field(
        ...,
        description="List of house features for prediction",
        max_length=1000
    )

class BatchPredictionResponse(BaseModel):
    """
    Response model for batch predictions.
    """
    predictions: List[PredictionResponse]

class HealthCheckResponse(BaseModel):
    """
    Health check response model.
    """
    status: str = Field(..., example="active")
    version: str = Field(..., example="1.0.0")

class ModelInfoResponse(BaseModel):
    """
    Model information response model.
    """
    model_name: str
    features_required: List[str]
    model_loaded: bool
