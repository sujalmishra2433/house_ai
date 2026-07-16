"""
Visualization module for the California House Price Prediction Dashboard.
Provides modular, clean, and highly styled Plotly interactive visualizations.
"""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# Define premium dark theme styling elements
PLOTLY_THEME = "plotly_dark"
COLOR_ACCENT = "#8B5CF6"  # Violet
COLOR_SECONDARY = "#06B6D4"  # Cyan
COLOR_BG = "#0B0F19"      # Very Dark Blue

def plot_target_distribution(df: pd.DataFrame) -> go.Figure:
    """
    Plots the interactive distribution (histogram) of the target variable: median_house_value.
    """
    fig = px.histogram(
        df, 
        x="median_house_value", 
        nbins=50, 
        color_discrete_sequence=[COLOR_ACCENT],
        marginal="box",
        title="Distribution of Target: Median House Value ($)",
        template=PLOTLY_THEME
    )
    fig.update_layout(
        xaxis_title="Median House Value ($)",
        yaxis_title="Count",
        paper_bgcolor=COLOR_BG,
        plot_bgcolor=COLOR_BG,
        title_font=dict(size=18, color="#F3F4F6"),
        hovermode="x"
    )
    return fig

def plot_histogram(df: pd.DataFrame, column: str) -> go.Figure:
    """
    Plots a histogram for a specified numeric column.
    """
    fig = px.histogram(
        df, 
        x=column, 
        nbins=50, 
        color_discrete_sequence=[COLOR_SECONDARY],
        title=f"Distribution of {column.replace('_', ' ').title()}",
        template=PLOTLY_THEME
    )
    fig.update_layout(
        xaxis_title=column.replace('_', ' ').title(),
        yaxis_title="Count",
        paper_bgcolor=COLOR_BG,
        plot_bgcolor=COLOR_BG,
        title_font=dict(size=18, color="#F3F4F6")
    )
    return fig

def plot_box_plot(df: pd.DataFrame, column: str) -> go.Figure:
    """
    Plots a box plot for a specified numeric column to inspect outliers.
    """
    fig = px.box(
        df, 
        y=column, 
        color_discrete_sequence=[COLOR_ACCENT],
        title=f"Box Plot of {column.replace('_', ' ').title()}",
        template=PLOTLY_THEME
    )
    fig.update_layout(
        yaxis_title=column.replace('_', ' ').title(),
        paper_bgcolor=COLOR_BG,
        plot_bgcolor=COLOR_BG,
        title_font=dict(size=18, color="#F3F4F6")
    )
    return fig

def plot_scatter_income_vs_value(df: pd.DataFrame) -> go.Figure:
    """
    Plots a scatter plot showing the relationship between median_income and median_house_value.
    """
    # Sample data if too large to ensure smooth rendering
    sample_df = df.sample(n=min(5000, len(df)), random_state=42)
    fig = px.scatter(
        sample_df, 
        x="median_income", 
        y="median_house_value", 
        color="median_house_value",
        color_continuous_scale="Viridis",
        trendline="ols",
        trendline_color_override="red",
        title="Median Income vs. Median House Value",
        opacity=0.6,
        template=PLOTLY_THEME
    )
    fig.update_layout(
        xaxis_title="Median Income (tens of thousands of $)",
        yaxis_title="Median House Value ($)",
        paper_bgcolor=COLOR_BG,
        plot_bgcolor=COLOR_BG,
        title_font=dict(size=18, color="#F3F4F6")
    )
    return fig

def plot_correlation_heatmap(df: pd.DataFrame) -> go.Figure:
    """
    Plots a correlation heatmap of all numerical columns in the dataset.
    """
    # Exclude non-numeric fields
    numeric_df = df.select_dtypes(include=[np.number])
    corr = numeric_df.corr()
    
    fig = go.Figure(
        data=go.Heatmap(
            z=corr.values,
            x=corr.columns,
            y=corr.columns,
            colorscale="RdBu",
            zmin=-1,
            zmax=1,
            text=np.round(corr.values, 2),
            texttemplate="%{text}",
            showscale=True
        )
    )
    fig.update_layout(
        title="Interactive Correlation Heatmap",
        template=PLOTLY_THEME,
        paper_bgcolor=COLOR_BG,
        plot_bgcolor=COLOR_BG,
        title_font=dict(size=18, color="#F3F4F6"),
        xaxis_showgrid=False,
        yaxis_showgrid=False
    )
    return fig

def plot_scatter_matrix(df: pd.DataFrame) -> go.Figure:
    """
    Plots a scatter matrix (pair plot) for a key subset of columns to analyze multivariate relationships.
    """
    key_cols = ["median_house_value", "median_income", "housing_median_age", "total_rooms"]
    sample_df = df.sample(n=min(1000, len(df)), random_state=42)
    
    fig = px.scatter_matrix(
        sample_df,
        dimensions=key_cols,
        color="median_house_value",
        color_continuous_scale="Viridis",
        title="Scatter Matrix (Pair Plot) of Key Features",
        template=PLOTLY_THEME
    )
    fig.update_layout(
        paper_bgcolor=COLOR_BG,
        plot_bgcolor=COLOR_BG,
        title_font=dict(size=18, color="#F3F4F6")
    )
    return fig

def plot_ocean_proximity_bar(df: pd.DataFrame) -> go.Figure:
    """
    Plots the count of records for each ocean proximity category.
    """
    counts = df["ocean_proximity"].value_counts().reset_index()
    counts.columns = ["ocean_proximity", "count"]
    
    fig = px.bar(
        counts,
        x="ocean_proximity",
        y="count",
        color="ocean_proximity",
        color_discrete_sequence=px.colors.qualitative.Pastel,
        title="Ocean Proximity Count Distribution",
        template=PLOTLY_THEME
    )
    fig.update_layout(
        xaxis_title="Ocean Proximity",
        yaxis_title="Count",
        paper_bgcolor=COLOR_BG,
        plot_bgcolor=COLOR_BG,
        title_font=dict(size=18, color="#F3F4F6"),
        showlegend=False
    )
    return fig

def plot_geo_scatter(df: pd.DataFrame) -> go.Figure:
    """
    Plots longitude vs latitude as a geographical scatter plot.
    Features: Color represents price, size represents population.
    """
    sample_df = df.sample(n=min(8000, len(df)), random_state=42)
    fig = px.scatter(
        sample_df,
        x="longitude",
        y="latitude",
        color="median_house_value",
        size="population",
        size_max=15,
        color_continuous_scale="jet",
        title="Geographic Price Map (Latitude vs Longitude)",
        hover_data=["median_income", "housing_median_age"],
        opacity=0.4,
        template=PLOTLY_THEME
    )
    fig.update_layout(
        xaxis_title="Longitude",
        yaxis_title="Latitude",
        paper_bgcolor=COLOR_BG,
        plot_bgcolor=COLOR_BG,
        title_font=dict(size=18, color="#F3F4F6")
    )
    return fig
