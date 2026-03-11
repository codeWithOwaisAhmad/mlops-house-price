import pandas as pd
import pytest
from src.data.preprocess import encode_features, split_data, scale_features

@pytest.fixture
def sample_house_data():
    """Create sample house data for testing"""
    return pd.DataFrame({
        "sqft_living": [2000, 3000, 1500, 2500, 1800],
        "bedrooms": [3, 4, 2, 4, 3],
        "bathrooms": [2.0, 3.0, 1.0, 2.5, 1.75],
        "zipcode": [98125, 98126, 98125, 98127, 98126],
        "price": [500000, 800000, 350000, 700000, 450000]
    })


class TestDataPreprocessing:
    
    def test_encode_features(self, sample_house_data):
        X = sample_house_data.drop("price", axis=1)
        
        # zipcode should be categorical
        X_encoded, encoders = encode_features(X, categorical_columns=["zipcode"])
        
        assert "zipcode" in encoders
        # 3 unique zipcodes in fixture
        assert len(encoders["zipcode"].classes_) == 3
        # Ensure values are transformed to 0, 1, 2
        assert set(X_encoded["zipcode"].unique()) == {0, 1, 2}

    def test_split_data(self, sample_house_data):
        X = sample_house_data.drop("price", axis=1)
        y = sample_house_data["price"]
        
        # test_size = 0.4 (2 out of 5 samples)
        X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.4, random_state=42)
        
        assert len(X_train) == 3
        assert len(X_test) == 2
        assert len(y_train) == 3
        assert len(y_test) == 2

    def test_scale_features(self, sample_house_data):
        X = sample_house_data.drop("price", axis=1)
        y = sample_house_data["price"]
        
        X_train, X_test, _, _ = split_data(X, y, test_size=0.4, random_state=42)
        
        X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)
        
        # Check if train data is mean=0, std=1
        for col in X_train.columns:
            mean_val = X_train_scaled[col].mean()
            std_val = X_train_scaled[col].std(ddof=0)
            
            assert abs(mean_val) < 1e-10  # close to 0
            assert abs(std_val - 1.0) < 1e-10  # close to 1
