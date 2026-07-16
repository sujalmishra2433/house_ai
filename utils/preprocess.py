"""
Preprocessing module for the California House Price Prediction Dashboard.
Provides functions for dataset loading, basic statistics extraction, data cleaning,
feature engineering, and scaling/encoding pipelines.
"""

import os
import urllib.request
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

DATA_URL = "https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.csv"
DATA_PATH = "housing.csv"

def download_dataset(url: str = DATA_URL, dest_path: str = DATA_PATH) -> str:
    """
    Downloads the California Housing dataset if it does not exist locally.
    
    Args:
        url (str): URL to download the dataset from.
        dest_path (str): Local path to save the dataset.
        
    Returns:
        str: Path to the downloaded dataset.
    """
    try:
        if not os.path.exists(dest_path):
            print(f"Downloading dataset from {url}...")
            # Bypass SSL certificate verification for local environments
            import ssl
            ssl._create_default_https_context = ssl._create_unverified_context
            
            # Set a user-agent to avoid potential HTTP 403 Forbidden issues
            opener = urllib.request.build_opener()
            opener.addheaders = [('User-Agent', 'Mozilla/5.0')]
            urllib.request.install_opener(opener)
            urllib.request.urlretrieve(url, dest_path)
            print("Download completed successfully.")
        else:
            print("Dataset already exists locally.")
        return dest_path
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        raise

def load_data(file_path: str = DATA_PATH) -> pd.DataFrame:
    """
    Loads the dataset from a CSV file.
    
    Args:
        file_path (str): Path to the CSV file.
        
    Returns:
        pd.DataFrame: Loaded dataset.
    """
    try:
        if not os.path.exists(file_path):
            download_dataset(DATA_URL, file_path)
        return pd.read_csv(file_path)
    except Exception as e:
        print(f"Error loading data from {file_path}: {e}")
        raise

def get_dataset_info(df: pd.DataFrame) -> dict:
    """
    Computes basic metadata and statistics of the dataset.
    
    Args:
        df (pd.DataFrame): Input DataFrame.
        
    Returns:
        dict: Metadata dictionary containing shape, columns, types, missing values, and duplicates.
    """
    try:
        info = {
            "shape": df.shape,
            "columns": list(df.columns),
            "dtypes": df.dtypes.astype(str).to_dict(),
            "missing_values": df.isnull().sum().to_dict(),
            "duplicate_count": int(df.duplicated().sum())
        }
        return info
    except Exception as e:
        print(f"Error extracting dataset info: {e}")
        raise

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Performs data cleaning: removing duplicate records.
    Note: Missing value imputation and scaling are done via pipelines
    to prevent data leakage during train/test splits.
    
    Args:
        df (pd.DataFrame): Input DataFrame.
        
    Returns:
        pd.DataFrame: Cleaned DataFrame with duplicates removed.
    """
    try:
        cleaned_df = df.drop_duplicates()
        return cleaned_df
    except Exception as e:
        print(f"Error cleaning data: {e}")
        raise

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Performs feature engineering by creating ratio attributes.
    
    Args:
        df (pd.DataFrame): Input DataFrame.
        
    Returns:
        pd.DataFrame: DataFrame with engineered features.
    """
    try:
        df_engineered = df.copy()
        
        # Prevent division by zero or NaN errors by using a small epsilon
        eps = 1e-5
        
        df_engineered['rooms_per_household'] = df_engineered['total_rooms'] / (df_engineered['households'] + eps)
        df_engineered['bedrooms_per_room'] = df_engineered['total_bedrooms'] / (df_engineered['total_rooms'] + eps)
        df_engineered['population_per_household'] = df_engineered['population'] / (df_engineered['households'] + eps)
        
        return df_engineered
    except Exception as e:
        print(f"Error engineering features: {e}")
        raise

def fit_preprocess_pipeline(df: pd.DataFrame):
    """
    Fits preprocessing objects (Imputer, Scaler, Encoder) on the training set.
    
    Args:
        df (pd.DataFrame): Training DataFrame (excluding target column).
        
    Returns:
        tuple: (imputer, scaler, encoder, numerical_cols, categorical_cols)
    """
    try:
        # Separate numerical and categorical columns
        categorical_cols = ['ocean_proximity']
        numerical_cols = [col for col in df.columns if col not in categorical_cols]
        
        # 1. Imputer for numerical attributes (using median strategy)
        imputer = SimpleImputer(strategy='median')
        imputer.fit(df[numerical_cols])
        
        # Impute temporary values to compute engineered features during pipeline fitting
        imputed_numeric = pd.DataFrame(imputer.transform(df[numerical_cols]), columns=numerical_cols)
        engineered_numeric = add_features(imputed_numeric)
        
        # Update numerical columns list to include the engineered columns
        new_numerical_cols = list(engineered_numeric.columns)
        
        # 2. Scaler for numerical attributes
        scaler = StandardScaler()
        scaler.fit(engineered_numeric)
        
        # 3. Encoder for categorical attributes
        encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
        encoder.fit(df[categorical_cols])
        
        return imputer, scaler, encoder, numerical_cols, new_numerical_cols, categorical_cols
    except Exception as e:
        print(f"Error fitting preprocessing pipeline: {e}")
        raise

def transform_data(df: pd.DataFrame, imputer, scaler, encoder, numerical_cols, new_numerical_cols, categorical_cols) -> np.ndarray:
    """
    Applies the fitted preprocessing pipeline to a DataFrame.
    
    Args:
        df (pd.DataFrame): Input DataFrame (excluding target column).
        imputer: Fitted SimpleImputer.
        scaler: Fitted StandardScaler.
        encoder: Fitted OneHotEncoder.
        numerical_cols (list): Original numerical column names.
        new_numerical_cols (list): Numerical column names after feature engineering.
        categorical_cols (list): Categorical column names.
        
    Returns:
        np.ndarray: Preprocessed feature array.
    """
    try:
        # 1. Impute missing values for original numerical columns
        imputed_numeric = pd.DataFrame(imputer.transform(df[numerical_cols]), columns=numerical_cols)
        
        # 2. Perform feature engineering
        engineered_numeric = add_features(imputed_numeric)
        
        # 3. Scale numerical features
        scaled_numeric = scaler.transform(engineered_numeric[new_numerical_cols])
        
        # 4. Encode categorical features
        encoded_categorical = encoder.transform(df[categorical_cols])
        
        # 5. Concatenate numerical and categorical features
        preprocessed_features = np.hstack([scaled_numeric, encoded_categorical])
        
        return preprocessed_features
    except Exception as e:
        print(f"Error transforming data: {e}")
        raise
