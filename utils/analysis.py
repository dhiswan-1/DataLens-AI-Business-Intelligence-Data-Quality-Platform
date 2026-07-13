import re
import datetime
import pandas as pd
import numpy as np
from typing import Dict, List, Any
from utils.quality_score import calculate_quality_score
from utils.helpers import setup_logger

logger = setup_logger("analysis")

def analyze_dataset(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Performs full diagnostics on a dataset:
    - Shape, Columns, Data types
    - Missing values count per column
    - Row duplicate count
    - Outliers per column using IQR
    - Semantic validation (negative/out-of-range ages, invalid email formatting, future dates)
    - Computes 5-dimension Quality Score
    """
    if df is None or df.empty:
        return {
            "original_rows": 0,
            "cleaned_rows": 0,
            "columns": [],
            "dtypes": {},
            "missing_values": {},
            "duplicate_count": 0,
            "outliers": {},
            "invalid_records": {},
            "quality_score_before": 0,
            "quality_score_after": 0
        }

    dtypes = {str(col): str(dtype) for col, dtype in df.dtypes.items()}
    missing_values = detect_missing_values(df)
    duplicate_count = detect_duplicates(df)
    outliers = detect_outliers(df)
    invalid_records = detect_invalid_data(df)

    analysis_results = {
        "original_rows": len(df),
        "columns": list(df.columns),
        "dtypes": dtypes,
        "missing_values": missing_values,
        "duplicate_count": duplicate_count,
        "outliers": outliers,
        "invalid_records": invalid_records
    }

    score = calculate_quality_score(df, analysis_results)
    analysis_results["quality_score_before"] = score
    analysis_results["quality_score_after"] = score

    return analysis_results

def detect_missing_values(df: pd.DataFrame) -> Dict[str, int]:
    """Counts null/missing cells for each column."""
    missing = df.isnull().sum()
    return {str(col): int(count) for col, count in missing.items()}

def detect_duplicates(df: pd.DataFrame) -> int:
    """Counts exact duplicate rows in the dataset."""
    return int(df.duplicated().sum())

def detect_outliers(df: pd.DataFrame) -> Dict[str, int]:
    """Detects outliers in numerical columns using IQR: [Q1 - 1.5*IQR, Q3 + 1.5*IQR]."""
    outliers = {}
    numerical_cols = df.select_dtypes(include=[np.number]).columns

    for col in numerical_cols:
        col_clean = df[col].dropna()
        if len(col_clean) < 4:
            outliers[str(col)] = 0
            continue

        q1 = col_clean.quantile(0.25)
        q3 = col_clean.quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        count = ((col_clean < lower_bound) | (col_clean > upper_bound)).sum()
        outliers[str(col)] = int(count)

    return outliers

def detect_invalid_data(df: pd.DataFrame) -> Dict[str, Dict[str, int]]:
    """Checks semantic rules for ages, emails, and date fields."""
    invalid_counts = {}
    today = datetime.date.today()
    email_regex = re.compile(r"^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$")

    for col in df.columns:
        col_str = str(col)
        col_lower = col_str.lower()
        invalid_counts[col_str] = {"total_invalid": 0}

        # Age validation
        if "age" in col_lower:
            vals = pd.to_numeric(df[col], errors="coerce")
            invalid_ages = ((vals < 0) | (vals > 120)).sum()
            non_numeric = (df[col].notnull() & vals.isnull()).sum()
            total = int(invalid_ages + non_numeric)
            invalid_counts[col_str]["total_invalid"] += total
            if total > 0:
                invalid_counts[col_str]["invalid_ages"] = total

        # Email validation
        elif "email" in col_lower:
            not_null_emails = df[col].dropna().astype(str)
            invalid_emails = 0
            for val in not_null_emails:
                val_stripped = val.strip()
                if not val_stripped or not email_regex.match(val_stripped):
                    invalid_emails += 1
            if invalid_emails > 0:
                invalid_counts[col_str]["total_invalid"] += invalid_emails
                invalid_counts[col_str]["invalid_email_format"] = invalid_emails

        # Date validation
        elif any(kw in col_lower for kw in ["date", "dob", "birth"]):
            not_null_dates = df[col].dropna()
            invalid_dates = 0
            for val in not_null_dates:
                if isinstance(val, (datetime.datetime, datetime.date)):
                    dt_val = val.date() if isinstance(val, datetime.datetime) else val
                    if dt_val > today:
                        invalid_dates += 1
                else:
                    try:
                        parsed_dt = pd.to_datetime(val, errors="coerce")
                        if pd.isna(parsed_dt):
                            invalid_dates += 1
                        elif parsed_dt.date() > today:
                            invalid_dates += 1
                    except Exception:
                        invalid_dates += 1

            if invalid_dates > 0:
                invalid_counts[col_str]["total_invalid"] += invalid_dates
                invalid_counts[col_str]["invalid_or_future_dates"] = invalid_dates

    return invalid_counts
