"""
Data Ingestion Module
=====================
Loads raw data from CSV and handles missing values.
"""

import logging
import pandas as pd
from pathlib import Path

logger = logging.getLogger(__name__)


def load_data(file_path: str) -> pd.DataFrame:
    """
    Load raw house data from a CSV file.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {file_path}")

    logger.info(f"Loading data from {file_path}")
    
    if path.suffix == ".csv":
        df = pd.read_csv(file_path)
    else:
        raise ValueError(f"Unsupported file format: {path.suffix}. Use .csv")

    logger.info(f"Loaded {len(df)} rows and {len(df.columns)} columns")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean raw data by dropping missing values.
    """
    initial_len = len(df)
    df_cleaned = df.dropna()
    dropped_count = initial_len - len(df_cleaned)
    
    if dropped_count > 0:
        logger.info(f"Dropped {dropped_count} rows with missing values.")
    else:
        logger.info("No missing values found.")
        
    return df_cleaned
