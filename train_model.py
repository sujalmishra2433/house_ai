"""
Training script for the House Price Prediction project.
Loads the California housing dataset, preprocesses it, trains a Linear Regression model,
evaluates it, and serializes the model and preprocessing assets.
"""

import os
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from utils.preprocess import (
    load_data,
    clean_data,
    fit_preprocess_pipeline,
    transform_data
)

def compute_metrics(y_true, y_pred, num_features):
    """
    Computes regression evaluation metrics.
    """
    n = len(y_true)
    p = num_features
    
    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    
    # Adjusted R2
    if n - p - 1 > 0:
        adj_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1)
    else:
        adj_r2 = r2  # Fallback if degrees of freedom are insufficient
        
    return {
        "R2": r2,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "Adjusted_R2": adj_r2
    }

def main():
    print("--- Starting House Price Model Training ---")
    
    # 1. Data Loading
    df = load_data("housing.csv")
    print(f"Dataset shape loaded: {df.shape}")
    
    # 2. Data Cleaning (removing duplicates)
    df_cleaned = clean_data(df)
    print(f"Dataset shape after removing duplicates: {df_cleaned.shape}")
    
    # 3. Target and Features Split
    target_col = "median_house_value"
    
    # Drop rows where target is missing
    df_cleaned = df_cleaned.dropna(subset=[target_col])
    
    X = df_cleaned.drop(columns=[target_col])
    y = df_cleaned[target_col]
    
    # 4. Train-Test Split (80% Train, 20% Test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )
    print(f"Training features shape: {X_train.shape}")
    print(f"Testing features shape: {X_test.shape}")
    
    # 5. Fit Preprocessing Pipeline
    print("Fitting preprocessing pipeline (Imputer, Scaler, Encoder)...")
    imputer, scaler, encoder, numerical_cols, new_numerical_cols, categorical_cols = fit_preprocess_pipeline(X_train)
    
    # Transform train and test features
    X_train_preprocessed = transform_data(
        X_train, imputer, scaler, encoder, numerical_cols, new_numerical_cols, categorical_cols
    )
    X_test_preprocessed = transform_data(
        X_test, imputer, scaler, encoder, numerical_cols, new_numerical_cols, categorical_cols
    )
    
    print(f"Preprocessed train shape: {X_train_preprocessed.shape}")
    
    # Get total feature names for display
    # Categorical feature names after one-hot encoding
    encoded_cat_names = list(encoder.get_feature_names_out(categorical_cols))
    all_feature_names = new_numerical_cols + encoded_cat_names
    num_features = len(all_feature_names)
    
    # 6. Train Linear Regression Model
    print("Training Linear Regression model...")
    model = LinearRegression()
    model.fit(X_train_preprocessed, y_train)
    
    # Model parameters
    intercept = model.intercept_
    coefficients = model.coef_
    
    print("\n--- Model Coefficients ---")
    print(f"Intercept: {intercept:.4f}")
    equation_terms = [f"{intercept:.4f}"]
    for name, coef in zip(all_feature_names, coefficients):
        print(f"{name}: {coef:.4f}")
        equation_terms.append(f"({coef:.4f} * {name})")
    
    equation = "median_house_value = " + " + ".join(equation_terms)
    print("\nModel Equation:")
    print(equation[:300] + " ... (truncated)" if len(equation) > 300 else equation)
    
    # 7. Model Evaluation
    y_train_pred = model.predict(X_train_preprocessed)
    y_test_pred = model.predict(X_test_preprocessed)
    
    train_metrics = compute_metrics(y_train, y_train_pred, num_features)
    test_metrics = compute_metrics(y_test, y_test_pred, num_features)
    
    print("\n--- Model Performance ---")
    print(f"Train R2 Score: {train_metrics['R2']:.4f}")
    print(f"Test R2 Score:  {test_metrics['R2']:.4f}")
    print(f"Train MAE:       ${train_metrics['MAE']:.2f}")
    print(f"Test MAE:        ${test_metrics['MAE']:.2f}")
    print(f"Train RMSE:      ${train_metrics['RMSE']:.2f}")
    print(f"Test RMSE:       ${test_metrics['RMSE']:.2f}")
    print(f"Test Adj. R2:    {test_metrics['Adjusted_R2']:.4f}")
    
    # 8. Save Model and Preprocessing Assets
    # Save the model
    with open("model.pkl", "wb") as f:
        pickle.dump(model, f)
    
    # Save scaler and imputer data bundled together to match folder structure
    scaler_bundle = {
        "scaler": scaler,
        "imputer": imputer,
        "numerical_cols": numerical_cols,
        "new_numerical_cols": new_numerical_cols,
        "categorical_cols": categorical_cols
    }
    with open("scaler.pkl", "wb") as f:
        pickle.dump(scaler_bundle, f)
        
    # Save encoder bundle
    encoder_bundle = {
        "encoder": encoder,
        "categorical_cols": categorical_cols
    }
    with open("encoder.pkl", "wb") as f:
        pickle.dump(encoder_bundle, f)
        
    print("\nAll assets successfully saved: 'model.pkl', 'scaler.pkl', 'encoder.pkl'")
    
    # Save a small text file with model performance details for app consumption
    metrics_bundle = {
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
        "intercept": intercept,
        "coefficients": coefficients.tolist(),
        "feature_names": all_feature_names,
        "equation": equation
    }
    with open("metrics.pkl", "wb") as f:
        pickle.dump(metrics_bundle, f)
    print("Saved 'metrics.pkl' containing metrics and equation.")

if __name__ == "__main__":
    main()
