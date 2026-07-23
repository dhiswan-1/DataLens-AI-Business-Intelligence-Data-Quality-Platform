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
    sb = min(100, max(0, score_before))
    sa = min(100, max(0, score_after)) if score_after is not None else None
    display_val = sa if sa is not None else sb

    fig = go.Figure()

    fig.add_trace(go.Indicator(
        mode="gauge+number+delta",
        value=display_val,
        delta={'reference': sb, 'increasing': {'color': "#2ecc71"}},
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
    """Plots a missingness summary displaying Missing Percentage using Plotly and Matplotlib image if save_path provided."""
    missing_counts = df.isnull().sum()
    missing_df = pd.DataFrame({'Column': missing_counts.index, 'Missing_Count': missing_counts.values})
    missing_df['Percentage'] = (missing_df['Missing_Count'] / len(df)) * 100.0 if len(df) > 0 else 0.0
    missing_df['Percentage_Rounded'] = missing_df['Percentage'].round(1)
    missing_df['Percentage_Text'] = missing_df['Percentage_Rounded'].astype(str) + '%'

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.figure(figsize=(8, 4))
        plt.barh(missing_df['Column'], missing_df['Percentage'], color='#e74c3c')
        plt.xlabel("Missing Percentage (%)")
        plt.title("Missing Percentage per Column")
        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close()

    fig = px.bar(
        missing_df,
        x='Percentage',
        y='Column',
        orientation='h',
        text='Percentage_Text',
        title="Missing Values Percentage by Column",
        color='Percentage',
        color_continuous_scale='Reds'
    )
    fig.update_layout(height=350, margin=dict(l=20, r=20, t=40, b=20), xaxis_title="Missing Percentage (%)")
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

def plot_department_distribution(df: pd.DataFrame) -> Optional[go.Figure]:
    """Generates a Bar Chart for Department or categorical feature distribution, replacing Employee_ID chart."""
    if df is None or df.empty:
        return None

    target_col = None

    for col in df.columns:
        col_lower = str(col).lower()
        if any(kw in col_lower for kw in ["dept", "department", "category", "role", "team", "group", "division", "sector"]):
            target_col = col
            break

    if not target_col:
        for col in df.columns:
            if df[col].dtype == object or str(df[col].dtype) == "category":
                nunique = df[col].nunique()
                if 2 <= nunique <= 25:
                    target_col = col
                    break

    if not target_col:
        obj_cols = list(df.select_dtypes(include=[object, "string", "category"]).columns)
        if obj_cols:
            target_col = obj_cols[0]

    if not target_col:
        return None

    counts = df[target_col].dropna().value_counts().reset_index()
    counts.columns = [str(target_col), "Count"]

    fig = px.bar(
        counts,
        x=str(target_col),
        y="Count",
        text="Count",
        title=f"{target_col} Distribution",
        color="Count",
        color_continuous_scale="Viridis"
    )
    fig.update_layout(height=350, margin=dict(l=20, r=20, t=40, b=20), xaxis_title=str(target_col), yaxis_title="Count")
    return fig

def plot_invalid_fields_bar(invalid_records: Dict[str, Any]) -> Optional[go.Figure]:
    """Generates a Bar Chart breakdown for Invalid Semantic Fields."""
    inv_data = []
    if isinstance(invalid_records, dict):
        for col, info in invalid_records.items():
            if isinstance(info, dict) and info.get("total_invalid", 0) > 0:
                inv_data.append({"Column": col, "Invalid_Count": info.get("total_invalid")})

    if not inv_data:
        return None

    inv_df = pd.DataFrame(inv_data)
    fig = px.bar(
        inv_df,
        x="Column",
        y="Invalid_Count",
        text="Invalid_Count",
        title="Invalid Semantic Fields Overview",
        color="Invalid_Count",
        color_continuous_scale="Oranges"
    )
    fig.update_layout(height=350, margin=dict(l=20, r=20, t=40, b=20), yaxis_title="Invalid Cell Count")
    return fig

def plot_dtype_distribution(df: pd.DataFrame) -> Optional[go.Figure]:
    """Generates a Donut Chart showing distribution of Numeric, Categorical, and Datetime columns."""
    if df is None or df.empty:
        return None

    num_cnt = 0
    cat_cnt = 0
    dt_cnt = 0

    for col in df.columns:
        dtype = df[col].dtype
        col_lower = str(col).lower()
        if pd.api.types.is_numeric_dtype(dtype) and not pd.api.types.is_bool_dtype(dtype):
            num_cnt += 1
        elif pd.api.types.is_datetime64_any_dtype(dtype) or any(kw in col_lower for kw in ["date", "dob", "birth", "time", "created"]):
            dt_cnt += 1
        else:
            cat_cnt += 1

    dtype_df = pd.DataFrame({
        "Category": ["Numeric Columns", "Categorical Columns", "Datetime Columns"],
        "Count": [num_cnt, cat_cnt, dt_cnt]
    })
    dtype_df = dtype_df[dtype_df["Count"] > 0]

    if dtype_df.empty:
        return None

    fig = px.pie(
        dtype_df,
        names="Category",
        values="Count",
        hole=0.4,
        title="Data Type Distribution",
        color="Category",
        color_discrete_map={
            "Numeric Columns": "#3498db",
            "Categorical Columns": "#9b59b6",
            "Datetime Columns": "#1abc9c"
        }
    )
    fig.update_layout(height=350, margin=dict(l=20, r=20, t=40, b=20))
    return fig

def plot_histograms(df: pd.DataFrame) -> Optional[go.Figure]:
    """Generates numerical distributions overview using Plotly."""
    return plot_department_distribution(df)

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

