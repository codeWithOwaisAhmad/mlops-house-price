import pytest
from fastapi.testclient import TestClient
from app.main import app

# Create a test client
client = TestClient(app)

class TestFastAPI:
    
    def test_root_endpoint(self):
        response = client.get("/")
        assert response.status_code == 200
        assert "message" in response.json()
        
    def test_health_check(self):
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "active"
        
    def test_prediction_validation_error(self):
        """Testing Pydantic validation on bad data"""
        bad_data = {
            "sqft_living": -500,  # invalid (gt 0)
            "bedrooms": 3,
            "bathrooms": 2,
            "zipcode": 98125
        }
        response = client.post("/predict", json=bad_data)
        assert response.status_code == 422  # Unprocessable Entity
        
    def test_prediction_fails_gracefully_without_model(self):
        """
        Since we haven't trained a model inside the test environment,
        calling /predict directly should return 503 instead of crashing.
        """
        good_data = {
            "sqft_living": 2000,
            "bedrooms": 3,
            "bathrooms": 2,
            "zipcode": 98125
        }
        response = client.post("/predict", json=good_data)
        assert response.status_code == 503
        assert "Model is not loaded" in response.json()["detail"]
