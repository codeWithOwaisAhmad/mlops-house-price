import pandas as pd
import pytest
from sklearn.ensemble import GradientBoostingRegressor

from src.model.train import train_model
from src.model.evaluate import evaluate_model
from src.model.predict import preprocess_input, predict

@pytest.fixture
def synthetic_data():
    import numpy as np
    np.random.seed(42)
    # Generate 100 samples
    X = pd.DataFrame({
        "sqft_living": np.random.randint(1000, 5000, 100),
        "bedrooms": np.random.randint(1, 6, 100),
        "bathrooms": np.random.uniform(1.0, 4.0, 100),
        "zipcode": np.random.randint(0, 5, 100),  # encoded mock
    })
    # Mock price: ~100x sqft + 50000x bed + 20000x bath + noise
    y = X["sqft_living"] * 100 + X["bedrooms"] * 50000 + X["bathrooms"] * 20000 + np.random.normal(0, 10000, 100)
    return X, y


class TestModelPipeline:
    
    def test_train_model(self, synthetic_data):
        X, y = synthetic_data
        
        params = {"n_estimators": 10, "learning_rate": 0.1, "random_state": 42}
        model = train_model(X, y, params)
        
        assert isinstance(model, GradientBoostingRegressor)
        assert hasattr(model, "predict")
        
        # Check prediction shape
        preds = model.predict(X)
        assert len(preds) == len(X)
        
    def test_evaluate_model(self, synthetic_data):
        X, y = synthetic_data
        
        params = {"n_estimators": 50, "random_state": 42}
        model = train_model(X, y, params)
        
        metrics = evaluate_model(model, X, y, "test")
        
        assert "test_mae" in metrics
        assert "test_rmse" in metrics
        assert "test_r2" in metrics
        assert metrics["test_mae"] > 0
        assert metrics["test_rmse"] > 0
        assert metrics["test_r2"] <= 1.0
        
    def test_predict_preprocessing_and_inference(self, synthetic_data):
        X, y = synthetic_data
        
        # Train a mock model & fit scaler/encoder
        model = train_model(X, y, {"n_estimators": 5, "random_state": 42})
        
        from sklearn.preprocessing import StandardScaler, LabelEncoder
        scaler = StandardScaler()
        X_scaled = X.copy()
        X_scaled[X.columns] = scaler.fit_transform(X[X.columns])
        
        encoders = {"zipcode": LabelEncoder().fit([98101, 98102, 98103])}
        
        # Test input dict
        raw_input = {
            "sqft_living": 2000,
            "bedrooms": 3,
            "bathrooms": 2.0,
            "zipcode": 98101
        }
        
        # Step 1: Preprocess Input
        df_processed = preprocess_input(raw_input, scaler, encoders)
        assert df_processed.shape == (1, 4)
        # Zipcode replaced by 0 (since 98101 is the first class)
        # Scaled values applied
        
        # Step 2: Predict
        result = predict(model, scaler, encoders, raw_input)
        assert "price" in result
        assert "currency" in result
        assert isinstance(result["price"], float)
        assert result["currency"] == "USD"
