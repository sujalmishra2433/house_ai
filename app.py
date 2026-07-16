"""
Main Streamlit Dashboard application for the House Price Prediction project.
Provides a premium dark theme interface with sidebar navigation across 9 pages.
"""

import os
import pickle
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

from utils.preprocess import (
    load_data,
    clean_data,
    get_dataset_info,
    fit_preprocess_pipeline,
    transform_data,
    add_features
)
from utils.visualization import (
    plot_target_distribution,
    plot_histogram,
    plot_box_plot,
    plot_scatter_income_vs_value,
    plot_correlation_heatmap,
    plot_scatter_matrix,
    plot_ocean_proximity_bar,
    plot_geo_scatter
)
from utils.prediction import predict_price, METRICS_PATH

# Page Configuration
st.set_page_config(
    page_title="California House Price Predictor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Premium Styling (Dark Theme & Glassmorphism)
CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    .stApp {
        background-color: #0B0F19;
        color: #F3F4F6;
    }
    
    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #0F172A !important;
        border-right: 1px solid rgba(139, 92, 246, 0.2);
    }
    
    /* Headers */
    h1, h2, h3 {
        color: #FFFFFF !important;
        font-weight: 700 !important;
        letter-spacing: -0.02em;
    }
    
    /* Metrics cards */
    .metric-container {
        display: flex;
        flex-wrap: wrap;
        gap: 15px;
        margin-bottom: 20px;
    }
    
    .metric-card {
        background: rgba(30, 41, 59, 0.6);
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        border: 1px solid rgba(139, 92, 246, 0.25);
        border-radius: 16px;
        padding: 24px;
        flex: 1;
        min-width: 200px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.3);
        transition: all 0.3s ease;
    }
    
    .metric-card:hover {
        transform: translateY(-4px);
        border-color: rgba(6, 182, 212, 0.6);
        box-shadow: 0 12px 40px 0 rgba(6, 182, 212, 0.15);
    }
    
    .metric-title {
        font-size: 0.85rem;
        color: #94A3B8;
        text-transform: uppercase;
        font-weight: 600;
        letter-spacing: 0.08em;
        margin-bottom: 8px;
    }
    
    .metric-value {
        font-size: 2.25rem;
        color: #06B6D4;
        font-weight: 700;
        line-height: 1.2;
    }
    
    .metric-value-violet {
        color: #A78BFA;
    }
    
    /* Buttons */
    div.stButton > button {
        background: linear-gradient(135deg, #7C3AED 0%, #0891B2 100%) !important;
        color: white !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 10px 24px !important;
        font-weight: 600 !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 4px 15px rgba(124, 58, 237, 0.3) !important;
    }
    
    div.stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 20px rgba(6, 182, 212, 0.5) !important;
    }
    
    /* Box decorations */
    .info-box {
        background: rgba(15, 23, 42, 0.8);
        border-left: 5px solid #8B5CF6;
        padding: 20px;
        border-radius: 8px;
        margin: 15px 0;
    }
    
    .success-box {
        background: rgba(6, 78, 59, 0.4);
        border-left: 5px solid #10B981;
        padding: 20px;
        border-radius: 8px;
        margin: 15px 0;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# Session State Initialization
if "df" not in st.session_state:
    try:
        st.session_state.df = load_data()
    except Exception as e:
        st.error(f"Error loading initial dataset: {e}")

# Load model assets if they exist
def load_assets_safe():
    if os.path.exists("model.pkl") and os.path.exists("scaler.pkl") and os.path.exists("encoder.pkl") and os.path.exists("metrics.pkl"):
        try:
            with open("model.pkl", "rb") as f:
                st.session_state.model = pickle.load(f)
            with open("scaler.pkl", "rb") as f:
                st.session_state.scaler_bundle = pickle.load(f)
            with open("encoder.pkl", "rb") as f:
                st.session_state.encoder_bundle = pickle.load(f)
            with open("metrics.pkl", "rb") as f:
                st.session_state.metrics_bundle = pickle.load(f)
            st.session_state.assets_loaded = True
        except Exception:
            st.session_state.assets_loaded = False
    else:
        st.session_state.assets_loaded = False

if "assets_loaded" not in st.session_state or not st.session_state.assets_loaded:
    load_assets_safe()

# Sidebar Navigation
st.sidebar.markdown(
    "<h1 style='text-align: center; color: #8B5CF6; margin-bottom: 0px;'>House Price AI</h1>", 
    unsafe_allow_html=True
)
st.sidebar.markdown(
    "<p style='text-align: center; color: #94A3B8; font-size: 0.85rem; margin-top:0px;'>California Housing Analytics & ML</p>",
    unsafe_allow_html=True
)

st.sidebar.markdown("---")

navigation = st.sidebar.radio(
    "Navigation Menu",
    [
        "🏠 Home",
        "📂 Dataset",
        "🧹 Data Cleaning",
        "📊 Exploratory Data Analysis",
        "📈 Insights",
        "🤖 Model Training",
        "📉 Evaluation",
        "💰 Predict House Price",
        "ℹ️ About"
    ]
)

# ----------------- PAGE: HOME -----------------
if navigation == "🏠 Home":
    st.title("🏠 California House Price Prediction Dashboard")
    st.write(
        "Welcome to the **House Price Prediction Dashboard**, a production-grade machine learning "
        "application built to explore, analyze, and predict median house values in California."
    )
    
    # Try to load and show cover image if present
    if os.path.exists("images/dashboard_banner.png"):
        st.image("images/dashboard_banner.png", use_container_width=True)
        
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### 🌟 Project Goals")
        st.write(
            "1. **Perform Exploratory Data Analysis (EDA)** using interactive charting built with Plotly.\n"
            "2. **Extract Automatic Business Insights** outlining locations, densities, correlations, and outliers.\n"
            "3. **Train & Evaluate a Machine Learning Pipeline** using Linear Regression, and save assets.\n"
            "4. **Deliver a Real-Time Prediction System** that allows end-users to input custom parameters and estimate values."
        )
        
    with col2:
        st.markdown("### 📂 Project Architecture")
        st.markdown(
            "```\n"
            "HousePricePrediction/\n"
            "├── app.py                  # Streamlit application\n"
            "├── train_model.py          # Machine learning training script\n"
            "├── housing.csv             # California Housing Dataset\n"
            "├── model.pkl / scaler.pkl  # Serialized ML assets\n"
            "├── requirements.txt        # Package dependencies\n"
            "├── utils/\n"
            "│   ├── preprocess.py       # Data cleaning & engineering\n"
            "│   ├── prediction.py       # Predict interface\n"
            "│   └── visualization.py    # Plotly interactive layouts\n"
            "└── notebooks/\n"
            "    └── EDA.ipynb           # Exploratory notebook\n"
            "```"
        )
        
    st.markdown("---")
    st.markdown("### 🚦 Quick Start Guide")
    st.write(
        "To navigate the dashboard, use the **Sidebar Navigation Menu** on the left. "
        "You can inspect the dataset, clean data, run interactive EDA, check evaluation metrics, "
        "or perform individual prediction scenarios."
    )

# ----------------- PAGE: DATASET -----------------
elif navigation == "📂 Dataset":
    st.title("📂 Dataset Management")
    st.write("Upload a custom dataset or view and download the current active dataset.")
    
    # 1. Dataset Upload
    uploaded_file = st.file_uploader("Upload New Dataset (CSV)", type=["csv"])
    if uploaded_file is not None:
        try:
            new_df = pd.read_csv(uploaded_file)
            st.session_state.df = new_df
            st.success("New dataset successfully uploaded and loaded into active memory!")
        except Exception as e:
            st.error(f"Error reading uploaded file: {e}")
            
    # 2. View active dataset
    df = st.session_state.df
    info = get_dataset_info(df)
    
    st.markdown("### 📊 Dataset Metadata")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(
            f"<div class='metric-card'><div class='metric-title'>Dataset Shape</div>"
            f"<div class='metric-value'>{info['shape'][0]:,} rows<br><span style='font-size:1.2rem;color:#94A3B8'>{info['shape'][1]} columns</span></div></div>",
            unsafe_allow_html=True
        )
    with col2:
        st.markdown(
            f"<div class='metric-card'><div class='metric-title'>Missing Cells</div>"
            f"<div class='metric-value'>{sum(info['missing_values'].values()):,} cells</div></div>",
            unsafe_allow_html=True
        )
    with col3:
        st.markdown(
            f"<div class='metric-card'><div class='metric-title'>Duplicate Rows</div>"
            f"<div class='metric-value'>{info['duplicate_count']:,} rows</div></div>",
            unsafe_allow_html=True
        )
        
    st.markdown("### 📋 Preview Data")
    st.dataframe(df.head(100), use_container_width=True)
    
    # Columns description
    with st.expander("🔍 Columns & Data Types"):
        col_type_df = pd.DataFrame({
            "Data Type": list(info['dtypes'].values()),
            "Missing Values": [info['missing_values'][col] for col in info['columns']]
        }, index=info['columns'])
        st.table(col_type_df)
        
    # Download Active Dataset
    csv_data = df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Download Active Dataset (CSV)",
        data=csv_data,
        file_name="california_housing_active.csv",
        mime="text/csv"
    )

# ----------------- PAGE: DATA CLEANING -----------------
elif navigation == "🧹 Data Cleaning":
    st.title("🧹 Data Cleaning & Feature Engineering")
    st.write(
        "Inspect columns, verify duplicate data, impute missing entries, and review "
        "engineered attributes."
    )
    
    df = st.session_state.df.copy()
    info = get_dataset_info(df)
    
    st.markdown("### 🔎 Current Missing Values")
    missing_df = pd.DataFrame({
        "Feature": list(info['missing_values'].keys()),
        "Missing Count": list(info['missing_values'].values())
    }).sort_values(by="Missing Count", ascending=False)
    
    # Display missing counts
    st.table(missing_df[missing_df["Missing Count"] > 0]) if sum(info['missing_values'].values()) > 0 else st.info("No missing values found in the active dataset!")
    
    st.markdown("### 🛠️ Perform Preprocessing & Cleaning")
    st.write(
        "Applying data cleaning will remove duplicates, impute missing numeric values with the column median, "
        "and generate engineered ratio attributes (`rooms_per_household`, `bedrooms_per_room`, `population_per_household`)."
    )
    
    if st.button("Clean Dataset & Feature Engineer"):
        with st.spinner("Processing..."):
            cleaned_df = clean_data(df)
            
            # Impute total_bedrooms missing values for demonstration in visualization
            if cleaned_df['total_bedrooms'].isnull().sum() > 0:
                median_val = cleaned_df['total_bedrooms'].median()
                cleaned_df['total_bedrooms'] = cleaned_df['total_bedrooms'].fillna(median_val)
                st.write(f"Imputed missing `total_bedrooms` values using median value: **{median_val}**")
                
            engineered_df = add_features(cleaned_df)
            st.session_state.df = engineered_df
            
            st.success("Dataset successfully cleaned and feature engineered!")
            st.rerun()
            
    st.markdown("### 🧠 Engineered Features explanation")
    st.markdown(
        "We create new indicators to extract relational spatial density from raw metrics:\n"
        "- **`rooms_per_household`** = `total_rooms` / `households` (measures home size/spaciousness)\n"
        "- **`bedrooms_per_room`** = `total_bedrooms` / `total_rooms` (measures room density and potential congestion)\n"
        "- **`population_per_household`** = `population` / `households` (measures local household size)"
    )

# ----------------- PAGE: EDA -----------------
elif navigation == "📊 Exploratory Data Analysis":
    st.title("📊 Exploratory Data Analysis (EDA)")
    st.write("Explore spatial, categorical, and numeric properties of the dataset dynamically using interactive Plotly charts.")
    
    df = st.session_state.df
    
    chart_selection = st.selectbox(
        "Choose Plotly Visualization",
        [
            "Target Distribution (median_house_value)",
            "Median Income vs House Price Scatter",
            "Latitude vs Longitude Price Map",
            "Correlation Heatmap",
            "Scatter Matrix (Pair Plot)",
            "Ocean Proximity Category Count",
            "Feature Distributions (Histograms & Box Plots)"
        ]
    )
    
    if chart_selection == "Target Distribution (median_house_value)":
        fig = plot_target_distribution(df)
        st.plotly_chart(fig, use_container_width=True)
        st.markdown(
            "**Observations:** The target distribution clearly shows a positive skew. "
            "There is also a prominent spike at **$500,001** which indicates values were capped. "
            "Our model needs to handle this cap, as it represents a ceiling on reported house prices."
        )
        
    elif chart_selection == "Median Income vs House Price Scatter":
        fig = plot_scatter_income_vs_value(df)
        st.plotly_chart(fig, use_container_width=True)
        st.markdown(
            "**Observations:** The relationship is strongly positive and linear. "
            "The horizontal cap line at $500,001 is visible here. "
            "Income is clearly the strongest predictor for housing values."
        )
        
    elif chart_selection == "Latitude vs Longitude Price Map":
        fig = plot_geo_scatter(df)
        st.plotly_chart(fig, use_container_width=True)
        st.markdown(
            "**Observations:** California coastal cities (San Francisco, Los Angeles area) "
            "contain the highest house prices (red dots). Coastal proximity highly dominates value, "
            "along with population concentration (represented by scatter size)."
        )
        
    elif chart_selection == "Correlation Heatmap":
        fig = plot_correlation_heatmap(df)
        st.plotly_chart(fig, use_container_width=True)
        st.markdown(
            "**Observations:** `median_income` has a high correlation (~0.69) with `median_house_value`. "
            "Variables like `total_rooms`, `total_bedrooms`, `population`, and `households` are highly "
            "correlated with each other (~0.9+), demonstrating severe **multicollinearity** which "
            "Linear Regression models are sensitive to."
        )
        
    elif chart_selection == "Scatter Matrix (Pair Plot)":
        fig = plot_scatter_matrix(df)
        st.plotly_chart(fig, use_container_width=True)
        
    elif chart_selection == "Ocean Proximity Category Count":
        fig = plot_ocean_proximity_bar(df)
        st.plotly_chart(fig, use_container_width=True)
        st.markdown(
            "**Observations:** The majority of blocks lie `<1H OCEAN` and `INLAND`. "
            "Properties on an `ISLAND` are extremely rare but highly valued."
        )
        
    elif chart_selection == "Feature Distributions (Histograms & Box Plots)":
        col_to_plot = st.selectbox("Select Column to Analyze", [c for c in df.columns if c != 'ocean_proximity'])
        
        col1, col2 = st.columns(2)
        with col1:
            fig_hist = plot_histogram(df, col_to_plot)
            st.plotly_chart(fig_hist, use_container_width=True)
        with col2:
            fig_box = plot_box_plot(df, col_to_plot)
            st.plotly_chart(fig_box, use_container_width=True)

# ----------------- PAGE: INSIGHTS -----------------
elif navigation == "📈 Insights":
    st.title("📈 Business & Data Insights")
    st.write("Below are automatically generated data insights highlighting critical relationships in the dataset.")
    
    df = st.session_state.df
    
    # Computations for insights
    avg_price = df["median_house_value"].mean()
    median_price = df["median_house_value"].median()
    
    # Proximity impact
    prox_stats = df.groupby("ocean_proximity")["median_house_value"].agg(["mean", "count"]).sort_values(by="mean", ascending=False)
    
    # Outliers
    q1 = df["median_house_value"].quantile(0.25)
    q3 = df["median_house_value"].quantile(0.75)
    iqr = q3 - q1
    outlier_thresh = q3 + 1.5 * iqr
    num_outliers = (df["median_house_value"] > outlier_thresh).sum()
    pct_outliers = (num_outliers / len(df)) * 100
    
    # Missing entries
    missing_count = df.isnull().sum().sum()
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 📊 Basic Price Summary")
        st.markdown(
            f"<div class='info-box'>"
            f"• <b>Average House Price</b>: ${avg_price:,.2f}<br>"
            f"• <b>Median House Price</b>: ${median_price:,.2f}<br>"
            f"• <b>Price Ceiling Cap Count</b>: {(df['median_house_value'] >= 500001).sum():,} properties ({((df['median_house_value'] >= 500001).sum()/len(df))*100:.2f}%)"
            f"</div>",
            unsafe_allow_html=True
        )
        
        st.markdown("### 🌎 Ocean Proximity Impact")
        st.write("Average price grouped by ocean proximity category:")
        formatted_prox = prox_stats.copy()
        formatted_prox["mean"] = formatted_prox["mean"].apply(lambda x: f"${x:,.2f}")
        st.table(formatted_prox)
        
    with col2:
        st.markdown("### ⚙️ Missing Values & Outliers")
        st.markdown(
            f"<div class='info-box'>"
            f"• <b>Missing Values</b>: {missing_count} cells observed in dataset.<br>"
            f"• <b>Statistical Outliers</b> (Above ${outlier_thresh:,.2f}): {num_outliers:,} properties ({pct_outliers:.2f}%)<br>"
            f"• <b>Collinearity Warning</b>: Extremely high correlation (~0.90+) between households, rooms, population, and bedrooms."
            f"</div>",
            unsafe_allow_html=True
        )
        
        st.markdown("### 🎯 Top Predictive Relationships")
        st.write(
            "1. **Median Income**: Highly correlated (+0.69) with price. As income increase by $10,000, "
            "predicted house price jumps by ~$40,000.\n"
            "2. **Inland Location**: Being located inland represents the single largest negative coefficient, "
            "driving down prices by nearly $50,000 on average relative to other properties.\n"
            "3. **Spaciousness (`rooms_per_household`)**: Possesses a strong positive relationship. Homes with "
            "more rooms per household command premium prices."
        )
        
    # Feature Importances Chart
    st.markdown("### 📊 Model Feature Importances (Normalized Coefficient Magnitudes)")
    if st.session_state.assets_loaded:
        metrics_bundle = st.session_state.metrics_bundle
        feature_names = metrics_bundle["feature_names"]
        coefs = metrics_bundle["coefficients"]
        
        importance_df = pd.DataFrame({
            "Feature": feature_names,
            "Coefficient": coefs,
            "Absolute Importance": np.abs(coefs)
        }).sort_values(by="Absolute Importance", ascending=True)
        
        fig = px.bar(
            importance_df,
            y="Feature",
            x="Coefficient",
            orientation="h",
            color="Coefficient",
            color_continuous_scale="RdBu",
            title="Feature Coefficients Sign & Magnitude",
            template=PLOTLY_THEME
        )
        fig.update_layout(
            paper_bgcolor=COLOR_BG,
            plot_bgcolor=COLOR_BG,
            title_font=dict(size=16, color="#F3F4F6")
        )
        st.plotly_chart(fig, use_container_width=True)
        st.info(
            "💡 **Interpretation:** Negative values represent features that drive home prices *down* "
            "(e.g., being located `INLAND` or moving further `longitude`/`latitude`), whereas positive values drive prices *up* "
            "(e.g., `median_income` or `ocean_proximity_ISLAND`)."
        )
    else:
        st.info("Train the model in the next tab to view linear regression importances.")

# ----------------- PAGE: MODEL TRAINING -----------------
elif navigation == "🤖 Model Training":
    st.title("🤖 Model Pipeline & Training")
    st.write("Trigger the machine learning training pipeline to fit, score, and serialize a new model using the active dataset.")
    
    df = st.session_state.df
    
    st.markdown("### 🛠️ Pipeline Details")
    st.write(
        "Our training process involves a linear pipeline:\n"
        "1. **Imputation**: Missing values filled using median values from the training split.\n"
        "2. **Feature Engineering**: Ratio features derived.\n"
        "3. **Scaling**: Numerical features normalized using `StandardScaler`.\n"
        "4. **Encoding**: Categorical `ocean_proximity` values transformed with `OneHotEncoder`.\n"
        "5. **Fitting**: Ordinary Least Squares (OLS) Linear Regression fit on 80% train data."
    )
    
    col1, col2 = st.columns(2)
    with col1:
        split_ratio = st.slider("Train/Test Split Ratio (Train %)", min_value=50, max_value=90, value=80)
        random_state = st.number_input("Random Seed (for reproducibility)", min_value=1, max_value=9999, value=42)
        
    with col2:
        st.write("### Model Target Variable")
        st.code("median_house_value")
        st.write("### Number of Features to Fit")
        st.code("9 Raw -> 16 Preprocessed")
        
    if st.button("Trigger Training Pipeline"):
        progress_bar = st.progress(0)
        
        try:
            progress_bar.progress(10)
            target_col = "median_house_value"
            
            # Clean targets
            df_cleaned = df.dropna(subset=[target_col]).drop_duplicates()
            X = df_cleaned.drop(columns=[target_col])
            y = df_cleaned[target_col]
            
            progress_bar.progress(30)
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=(100-split_ratio)/100, random_state=random_state
            )
            
            progress_bar.progress(50)
            imputer, scaler, encoder, numerical_cols, new_numerical_cols, categorical_cols = fit_preprocess_pipeline(X_train)
            X_train_preprocessed = transform_data(X_train, imputer, scaler, encoder, numerical_cols, new_numerical_cols, categorical_cols)
            X_test_preprocessed = transform_data(X_test, imputer, scaler, encoder, numerical_cols, new_numerical_cols, categorical_cols)
            
            progress_bar.progress(75)
            # Train model
            model = LinearRegression()
            model.fit(X_train_preprocessed, y_train)
            
            # Metrics
            y_train_pred = model.predict(X_train_preprocessed)
            y_test_pred = model.predict(X_test_preprocessed)
            
            from train_model import compute_metrics
            encoded_cat_names = list(encoder.get_feature_names_out(categorical_cols))
            all_feature_names = new_numerical_cols + encoded_cat_names
            
            train_metrics = compute_metrics(y_train, y_train_pred, len(all_feature_names))
            test_metrics = compute_metrics(y_test, y_test_pred, len(all_feature_names))
            
            # Serialization
            with open("model.pkl", "wb") as f:
                pickle.dump(model, f)
                
            scaler_bundle = {
                "scaler": scaler,
                "imputer": imputer,
                "numerical_cols": numerical_cols,
                "new_numerical_cols": new_numerical_cols,
                "categorical_cols": categorical_cols
            }
            with open("scaler.pkl", "wb") as f:
                pickle.dump(scaler_bundle, f)
                
            encoder_bundle = {
                "encoder": encoder,
                "categorical_cols": categorical_cols
            }
            with open("encoder.pkl", "wb") as f:
                pickle.dump(encoder_bundle, f)
                
            equation_terms = [f"{model.intercept_:.4f}"]
            for name, coef in zip(all_feature_names, model.coef_):
                equation_terms.append(f"({coef:.4f} * {name})")
            equation = "median_house_value = " + " + ".join(equation_terms)
            
            metrics_bundle = {
                "train_metrics": train_metrics,
                "test_metrics": test_metrics,
                "intercept": model.intercept_,
                "coefficients": model.coef_.tolist(),
                "feature_names": all_feature_names,
                "equation": equation
            }
            with open("metrics.pkl", "wb") as f:
                pickle.dump(metrics_bundle, f)
                
            progress_bar.progress(100)
            st.success("Model successfully retrained and assets serialized!")
            
            # Reload assets
            load_assets_safe()
            st.rerun()
            
        except Exception as e:
            st.error(f"Failed to complete training: {e}")

# ----------------- PAGE: EVALUATION -----------------
elif navigation == "📉 Evaluation":
    st.title("📉 Model Performance Evaluation")
    st.write("View the evaluation performance metrics of the trained Linear Regression model.")
    
    if not st.session_state.assets_loaded:
        st.warning("Model assets are not loaded. Please run the training pipeline first!")
    else:
        metrics_bundle = st.session_state.metrics_bundle
        train_m = metrics_bundle["train_metrics"]
        test_m = metrics_bundle["test_metrics"]
        
        st.markdown("### 📊 Metrics Comparison")
        
        col1, col2, col3, col4, col5 = st.columns(5)
        with col1:
            st.markdown(
                f"<div class='metric-card'><div class='metric-title'>Test R² Score</div>"
                f"<div class='metric-value'>{test_m['R2']:.4f}</div></div>",
                unsafe_allow_html=True
            )
        with col2:
            st.markdown(
                f"<div class='metric-card'><div class='metric-title'>Test Adj R²</div>"
                f"<div class='metric-value'>{test_m['Adjusted_R2']:.4f}</div></div>",
                unsafe_allow_html=True
            )
        with col3:
            st.markdown(
                f"<div class='metric-card'><div class='metric-title'>Test MAE</div>"
                f"<div class='metric-value-violet metric-value'>${test_m['MAE']:,.2f}</div></div>",
                unsafe_allow_html=True
            )
        with col4:
            st.markdown(
                f"<div class='metric-card'><div class='metric-title'>Test RMSE</div>"
                f"<div class='metric-value-violet metric-value'>${test_m['RMSE']:,.2f}</div></div>",
                unsafe_allow_html=True
            )
        with col5:
            st.markdown(
                f"<div class='metric-card'><div class='metric-title'>Train R²</div>"
                f"<div class='metric-value'>{train_m['R2']:.4f}</div></div>",
                unsafe_allow_html=True
            )
            
        st.markdown("---")
        
        st.markdown("### 📐 Model Equation")
        st.text_area("Linear Regression Equation", value=metrics_bundle["equation"], height=120)
        
        st.markdown("### 🎯 Actual vs Predicted House Prices")
        # To display predictions, we need to extract some predictions from our test set
        df = st.session_state.df
        target_col = "median_house_value"
        df_cleaned = df.dropna(subset=[target_col])
        X = df_cleaned.drop(columns=[target_col])
        y = df_cleaned[target_col]
        
        # Split test set using seed from original
        _, X_test, _, y_test = train_test_split(X, y, test_size=0.20, random_state=42)
        
        # Load preprocessing bundles
        scaler_bundle = st.session_state.scaler_bundle
        encoder_bundle = st.session_state.encoder_bundle
        
        X_test_prep = transform_data(
            X_test, 
            scaler_bundle["imputer"], 
            scaler_bundle["scaler"], 
            encoder_bundle["encoder"], 
            scaler_bundle["numerical_cols"], 
            scaler_bundle["new_numerical_cols"], 
            scaler_bundle["categorical_cols"]
        )
        
        y_test_pred = st.session_state.model.predict(X_test_prep)
        
        # Sample points to make plot faster
        plot_df = pd.DataFrame({
            "Actual": y_test,
            "Predicted": y_test_pred
        }).sample(n=min(2000, len(y_test)), random_state=42)
        
        fig = px.scatter(
            plot_df, 
            x="Actual", 
            y="Predicted", 
            labels={"Actual": "Actual Price ($)", "Predicted": "Predicted Price ($)"},
            title="OLS Residual Fit Plot (Actual vs. Predicted Prices)",
            opacity=0.5,
            template=PLOTLY_THEME
        )
        
        # Ideal line
        max_val = max(plot_df["Actual"].max(), plot_df["Predicted"].max())
        fig.add_trace(
            go.Scatter(
                x=[0, max_val],
                y=[0, max_val],
                mode='lines',
                name='Perfect Fit',
                line=dict(color='red', dash='dash')
            )
        )
        fig.update_layout(
            paper_bgcolor=COLOR_BG,
            plot_bgcolor=COLOR_BG,
            title_font=dict(size=18, color="#F3F4F6")
        )
        st.plotly_chart(fig, use_container_width=True)

# ----------------- PAGE: PREDICT -----------------
elif navigation == "💰 Predict House Price":
    st.title("💰 Real-Time Price Estimator")
    st.write("Fill in the block-level details below to compute the estimated median house price using the trained regression pipeline.")
    
    if not st.session_state.assets_loaded:
        st.warning("Model assets are not loaded. Please train the model first!")
    else:
        # Load unique values for ocean proximity from encoder
        encoder = st.session_state.encoder_bundle["encoder"]
        categories = list(encoder.categories_[0])
        
        with st.form("prediction_form"):
            col1, col2, col3 = st.columns(3)
            
            with col1:
                longitude = st.number_input("Longitude (e.g. -122.23)", value=-122.23, format="%.2f")
                latitude = st.number_input("Latitude (e.g. 37.88)", value=37.88, format="%.2f")
                median_income = st.number_input("Median Income (in $10,000s, e.g. 8.32)", min_value=0.1, max_value=20.0, value=8.3252, format="%.4f")
                
            with col2:
                housing_median_age = st.number_input("Housing Median Age (years)", min_value=1, max_value=100, value=41)
                total_rooms = st.number_input("Total Rooms", min_value=1, max_value=100000, value=880)
                total_bedrooms = st.number_input("Total Bedrooms", min_value=1, max_value=50000, value=129)
                
            with col3:
                population = st.number_input("Population", min_value=1, max_value=200000, value=322)
                households = st.number_input("Households", min_value=1, max_value=50000, value=126)
                ocean_proximity = st.selectbox("Ocean Proximity", categories)
                
            submit_button = st.form_submit_button(label="Predict Estimated House Value")
            
        if submit_button:
            input_data = {
                "longitude": longitude,
                "latitude": latitude,
                "housing_median_age": housing_median_age,
                "total_rooms": total_rooms,
                "total_bedrooms": total_bedrooms,
                "population": population,
                "households": households,
                "median_income": median_income,
                "ocean_proximity": ocean_proximity
            }
            
            with st.spinner("Calculating price..."):
                res = predict_price(input_data)
                
            st.markdown("### 🏆 Prediction Result")
            
            # Show price callout
            st.markdown(
                f"<div class='success-box' style='text-align:center;'>"
                f"<span style='font-size:1.5rem;color:#D1D5DB;font-weight:600;'>Estimated House Value</span><br>"
                f"<span style='font-size:3.5rem;color:#10B981;font-weight:700;'>${res['predicted_price']:,.2f}</span>"
                f"</div>",
                unsafe_allow_html=True
            )
            
            st.info(res["confidence_message"])
            
            # Download prediction results
            results_df = pd.DataFrame([input_data])
            results_df["predicted_median_house_value"] = res["predicted_price"]
            results_df["lower_bound_95"] = res["confidence_lower"]
            results_df["upper_bound_95"] = res["confidence_upper"]
            
            result_csv = results_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Download Prediction Result (CSV)",
                data=result_csv,
                file_name="house_price_prediction_result.csv",
                mime="text/csv"
            )

# ----------------- PAGE: ABOUT -----------------
elif navigation == "ℹ️ About":
    st.title("ℹ️ About the Model & Methodology")
    
    st.markdown("### 🤖 OLS Linear Regression")
    st.write(
        "Linear Regression models a linear relationship between a dependent target variable "
        "and one or more independent predictor features."
    )
    
    st.latex(r"y = \beta_0 + \beta_1 x_1 + \beta_2 x_2 + \dots + \beta_k x_k + \epsilon")
    
    st.markdown("### 📌 Mathematical Cost Function")
    st.write(
        "The model finds parameters that minimize the **Mean Squared Error (MSE)** using the "
        "Ordinary Least Squares method."
    )
    st.latex(r"J(\theta) = \text{MSE}(X, h_{\theta}) = \frac{1}{m} \sum_{i=1}^{m} \left( h_{\theta}(x^{(i)}) - y^{(i)} \right)^2")
    
    st.markdown("### 🏔️ Optimization via Gradient Descent")
    st.write(
        "Gradient Descent updates weights in the direction of steepest descent to minimize cost:"
    )
    st.latex(r"\theta_j := \theta_j - \alpha \frac{\partial}{\partial \theta_j} J(\theta)")
    
    st.markdown("### 🔬 Regression Assumptions")
    st.write(
        "For OLS estimates to be optimal, several assumptions must hold:\n"
        "1. **Linearity**: The target and predictors have a linear relationship.\n"
        "2. **Homoscedasticity**: Constant variance of regression error terms.\n"
        "3. **Independence**: Observations are independent (no autocorrelation).\n"
        "4. **Normality**: Residual errors are normally distributed."
    )
    
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### ✅ Advantages")
        st.markdown(
            "- **Interpretability**: Easily read the effect of each feature via coefficients.\n"
            "- **Computational Efficiency**: Extremely fast to train and evaluate.\n"
            "- **No Hyperparameter Tuning**: Closed-form mathematical solution."
        )
    with col2:
        st.markdown("#### ❌ Disadvantages")
        st.markdown(
            "- **Sensitive to Outliers**: Extreme values skew the OLS fit line.\n"
            "- **Suffers from Multicollinearity**: Correlated features increase coefficient variance.\n"
            "- **Assumption Rigidness**: Struggles with non-linear distributions."
        )
