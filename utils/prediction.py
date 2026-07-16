"""
Prediction module for the California House Price Prediction Dashboard.
Loads serialized pipeline assets, preprocesses single-instance user inputs,
executes predictions, and computes 95% prediction confidence intervals.
"""

import os
import pickle
import numpy as np
import pandas as pd

from utils.preprocess import transform_data

MODEL_PATH = "model.pkl"
SCALER_PATH = "scaler.pkl"
ENCODER_PATH = "encoder.pkl"
METRICS_PATH = "metrics.pkl"

def load_pipeline_assets():
    """
    Loads model, scaler bundle, and encoder bundle from serialized pickles.
    """
    try:
        if not os.path.exists(MODEL_PATH) or not os.path.exists(SCALER_PATH) or not os.path.exists(ENCODER_PATH):
            raise FileNotFoundError("Model assets are not fully trained or saved. Please run train_model.py first.")
            
        with open(MODEL_PATH, "rb") as f:
            model = pickle.load(f)
            
        with open(SCALER_PATH, "rb") as f:
            scaler_bundle = pickle.load(f)
            
        with open(ENCODER_PATH, "rb") as f:
            encoder_bundle = pickle.load(f)
            
        return model, scaler_bundle, encoder_bundle
    except Exception as e:
        print(f"Error loading pipeline assets: {e}")
        raise

def predict_price(input_data: dict) -> dict:
    """
    Performs preprocessing and prediction for a single user input.
    
    Args:
        input_data (dict): Dictionary containing the 9 raw features:
            - longitude
            - latitude
            - housing_median_age
            - total_rooms
            - total_bedrooms
            - population
            - households
            - median_income
            - ocean_proximity
            
    Returns:
        dict: Results dictionary containing:
            - predicted_price (float)
            - confidence_lower (float)
            - confidence_upper (float)
            - confidence_message (str)
    """
    try:
        # 1. Load trained assets
        model, scaler_bundle, encoder_bundle = load_pipeline_assets()
        
        # 2. Extract components
        scaler = scaler_bundle["scaler"]
        imputer = scaler_bundle["imputer"]
        numerical_cols = scaler_bundle["numerical_cols"]
        new_numerical_cols = scaler_bundle["new_numerical_cols"]
        categorical_cols = scaler_bundle["categorical_cols"]
        
        encoder = encoder_bundle["encoder"]
        
        # 3. Create DataFrame from input
        input_df = pd.DataFrame([input_data])
        
        # 4. Transform data using the pipeline
        preprocessed_input = transform_data(
            input_df, imputer, scaler, encoder, numerical_cols, new_numerical_cols, categorical_cols
        )
        
        # 5. Predict using the model
        prediction = model.predict(preprocessed_input)[0]
        
        # Ensure prediction is non-negative (house prices can't be negative)
        predicted_price = max(0.0, float(prediction))
        
        # 6. Compute Prediction Interval (Confidence)
        # We load RMSE from metrics.pkl. If not available, we use a standard default of $70,000.
        rmse = 70000.0
        if os.path.exists(METRICS_PATH):
            try:
                with open(METRICS_PATH, "rb") as f:
                    metrics_bundle = pickle.load(f)
                    rmse = metrics_bundle["test_metrics"]["RMSE"]
            except Exception:
                pass
                
        # 95% Prediction Interval: Pred +/- 1.96 * RMSE
        margin_of_error = 1.96 * rmse
        lower_bound = max(0.0, predicted_price - margin_of_error)
        upper_bound = predicted_price + margin_of_error
        
        confidence_message = (
            f"Based on historical model performance (RMSE: ${rmse:,.2f}), "
            f"we are 95% confident that the actual house price lies between "
            f"${lower_bound:,.2f} and ${upper_bound:,.2f}."
        )
        
        return {
            "predicted_price": predicted_price,
            "confidence_lower": lower_bound,
            "confidence_upper": upper_bound,
            "confidence_message": confidence_message,
            "rmse": rmse
        }
    except Exception as e:
        print(f"Error during prediction: {e}")
        raise
