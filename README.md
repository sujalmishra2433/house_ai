# California House Price Prediction Dashboard

A professional, end-to-end Machine Learning project and interactive analytics dashboard built to predict median house values in California block groups. 

---

## 🌟 Features

- **🏠 Home Page**: Summary of project architecture and quick-start instructions.
- **📂 Dataset Viewer**: Interactive metadata analyzer with statistics (shape, missing entries, duplicates) and data download capabilities.
- **🧹 Data Cleaning & Preprocessing**: Missing value imputation (using training-set medians), duplicate cleaning, and relational feature engineering.
- **📊 Interactive Exploratory Data Analysis (EDA)**: Dynamic Plotly visualizations including:
  - Latitude vs. Longitude geospatial scatter price maps (sized by population).
  - Target distribution analysis and numeric histograms/box plots.
  - Correlation heatmaps and interactive scatter matrices (pair plots).
  - Categorical bar charts for ocean proximity counts.
- **📈 Business & Data Insights**: Automatically computed summaries detailing prices, spatial impacts, outliers, and linear regression coefficient importances.
- **🤖 Custom Model Training**: Interactive train/test split adjustment and pipeline retraining capability.
- **📉 Evaluation Metrics**: Beautiful Streamlit metric cards displaying \(R^2\), Adjusted \(R^2\), MAE, and RMSE alongside OLS residual plots.
- **💰 Real-Time Price Estimator**: Interactive form to input block parameters and generate predictions with a calculated 95% confidence interval.
- **ℹ️ About & Methodology**: Academic-level summary of Ordinary Least Squares (OLS) Linear Regression, optimization, model assumptions, and pros/cons.

---

## 📂 Folder Structure

```
HousePricePrediction/
│
├── app.py                  # Main Streamlit dashboard application
├── train_model.py          # Machine learning pipeline training script
├── housing.csv             # Raw California housing dataset (downloaded automatically)
├── model.pkl               # Serialized Linear Regression model
├── scaler.pkl              # Serialized StandardScaler & Imputer bundle
├── encoder.pkl             # Serialized OneHotEncoder bundle
├── metrics.pkl             # Serialized training evaluation metrics
├── requirements.txt        # Package dependencies
├── README.md               # Project documentation
│
├── utils/
│   ├── preprocess.py       # Data cleaning, encoding, and engineering pipelines
│   ├── prediction.py       # Single-row prediction execution
│   └── visualization.py    # Custom Plotly plotting functions
│
├── images/
│   └── dashboard_banner.png # Generated UI banner
│
└── notebooks/
    └── EDA.ipynb           # Exploratory notebook
```

---

## 🛠️ Installation & Setup

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd house_ai
   ```

2. **Set up a Virtual Environment (Recommended)**:
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```

3. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Train the ML Model & Download Dataset**:
   This downloads the raw California Housing dataset and fits the initial preprocessing and ML models:
   ```bash
   python train_model.py
   ```

5. **Launch the Streamlit Dashboard**:
   ```bash
   streamlit run app.py
   ```

---

## 📊 Model Performance

Evaluated on the California Housing dataset using an 80/20 train/test split:

- **Train \(R^2\) Score**: 0.6582
- **Test \(R^2\) Score**: 0.5967
- **Test Adjusted \(R^2\)**: 0.5951
- **Test Mean Absolute Error (MAE)**: \$50,898.74
- **Test Root Mean Squared Error (RMSE)**: \$72,701.33

### Linear Regression Coefficients Sign & Magnitude:
- **`median_income`**: +\$78,904.44 (Strongest positive relationship)
- **`ocean_proximity_INLAND`**: -\$53,617.84 (Strongest negative location impact)
- **`ocean_proximity_ISLAND`**: +\$112,060.24 (Highly valued, though rare, properties)

---

## 🚀 Future Improvements

1. **Non-linear Models**: Integrate Random Forest, Gradient Boosting (XGBoost, LightGBM) to capture complex non-linear spatial dependencies.
2. **Advanced Feature Engineering**: Incorporate geographical distance calculations (distance to SF or LA city centers) to replace simple coordinate metrics.
3. **Hyperparameter Optimization**: Introduce grid/randomized search cross-validation strategies.
