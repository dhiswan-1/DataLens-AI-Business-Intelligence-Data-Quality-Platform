import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from typing import Dict, Any, Optional

def plot_quality_score_gauge(score_before: int, score_after: Optional[int] = None) -> go.Figure:
    """Generates an interactive Plotly Gauge indicator comparing Quality Score before vs after."""
    fig = go.Figure()

    display_val = score_after if score_after is not None else score_before

    fig.add_trace(go.Indicator(
        mode="gauge+number+delta",
        value=display_val,
        delta={'reference': score_before, 'increasing': {'color': "#2ecc71"}},
        title={'text': "Data Quality Score", 'font': {'size': 20, 'color': '#2c3e50'}},
        gauge={
            'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "#34495e"},
            'bar': {'color': "#3498db"},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "#e74c3c",
            'steps': [
                {'range': [0, 50], 'color': '#ffbe76'},
                {'range': [50, 80], 'color': '#f6e58d'},
                {'range': [80, 100], 'color': '#badc58'}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 90
            }
        }
    ))

    fig.update_layout(height=280, margin=dict(l=20, r=20, t=40, b=20))
    return fig

def plot_missing_value_heatmap(df: pd.DataFrame, save_path: Optional[str] = None) -> Optional[go.Figure]:
    """Plots a missingness summary heatmap using Plotly and outputs Matplotlib image if path provided."""
    missing_counts = df.isnull().sum()
    missing_df = pd.DataFrame({'Column': missing_counts.index, 'Missing_Count': missing_counts.values})
    missing_df['Percentage'] = (missing_df['Missing_Count'] / len(df)) * 100 if len(df) > 0 else 0

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.figure(figsize=(8, 4))
        plt.barh(missing_df['Column'], missing_df['Missing_Count'], color='#e74c3c')
        plt.xlabel("Missing Values Count")
        plt.title("Missing Values per Column")
        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close()

    fig = px.bar(
        missing_df,
        x='Missing_Count',
        y='Column',
        orientation='h',
        text='Missing_Count',
        title="Missing Values Overview by Column",
        color='Percentage',
        color_continuous_scale='Reds'
    )
    fig.update_layout(height=350, margin=dict(l=20, r=20, t=40, b=20))
    return fig

def plot_duplicate_summary(df: pd.DataFrame, save_path: Optional[str] = None) -> Optional[go.Figure]:
    """Generates a Pie Chart breakdown of Duplicate vs Unique rows."""
    dups = int(df.duplicated().sum())
    unique = len(df) - dups

    pie_data = pd.DataFrame({
        'Category': ['Unique Rows', 'Duplicate Rows'],
        'Count': [unique, dups]
    })

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.figure(figsize=(5, 4))
        plt.pie(pie_data['Count'], labels=pie_data['Category'], autopct='%1.1f%%', colors=['#2ecc71', '#e74c3c'])
        plt.title("Duplicate vs Unique Rows")
        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close()

    fig = px.pie(
        pie_data,
        names='Category',
        values='Count',
        title="Duplicate Row Ratio",
        color='Category',
        color_discrete_map={'Unique Rows': '#2ecc71', 'Duplicate Rows': '#e74c3c'}
    )
    fig.update_layout(height=350, margin=dict(l=20, r=20, t=40, b=20))
    return fig

def plot_correlation_matrix(df: pd.DataFrame, save_path: Optional[str] = None) -> Optional[go.Figure]:
    """Generates correlation heatmap matrix for numerical columns."""
    num_df = df.select_dtypes(include=[np.number])
    if num_df.empty or num_df.shape[1] < 2:
        return None

    corr = num_df.corr().round(2)

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.figure(figsize=(7, 5))
        plt.imshow(corr, cmap='coolwarm', interpolation='nearest')
        plt.colorbar()
        plt.xticks(range(len(corr.columns)), corr.columns, rotation=45, ha='right')
        plt.yticks(range(len(corr.columns)), corr.columns)
        plt.title("Numerical Features Correlation Matrix")
        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close()

    fig = px.imshow(
        corr,
        text_auto=True,
        aspect="auto",
        title="Numerical Features Correlation Matrix",
        color_continuous_scale="RdBu_r"
    )
    fig.update_layout(height=400, margin=dict(l=20, r=20, t=40, b=20))
    return fig

def plot_histograms(df: pd.DataFrame) -> Optional[go.Figure]:
    """Generates numerical distributions overview using Plotly."""
    num_cols = list(df.select_dtypes(include=[np.number]).columns)
    if not num_cols:
        return None

    first_col = num_cols[0]
    fig = px.histogram(df, x=first_col, marginal="box", title=f"Distribution of Column: {first_col}")
    fig.update_layout(height=350, margin=dict(l=20, r=20, t=40, b=20))
    return fig

def plot_outlier_boxplots(df: pd.DataFrame) -> Optional[go.Figure]:
    """Plots Boxplots for all numerical columns to visualize IQR outliers."""
    num_cols = list(df.select_dtypes(include=[np.number]).columns)
    if not num_cols:
        return None

    fig = go.Figure()
    for col in num_cols:
        fig.add_trace(go.Box(y=df[col], name=str(col)))

    fig.update_layout(title="Numerical Feature Outlier Boxplots (IQR Bounds)", height=400, margin=dict(l=20, r=20, t=40, b=20))
    return fig
