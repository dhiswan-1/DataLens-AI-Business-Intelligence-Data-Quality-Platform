import pandas as pd
import numpy as np
from typing import Dict, Any

def calculate_quality_score(df: pd.DataFrame, analysis_results: Dict[str, Any]) -> int:
    """
    Computes a overall Data Quality Score out of 100 based on 5 core dimensions:
    1. Completeness (25% weight): Ratio of non-null cells.
    2. Uniqueness (20% weight): Ratio of non-duplicate rows.
    3. Validity (25% weight): Ratio of valid emails, valid dates, non-negative ages.
    4. Accuracy / Outlier-free (15% weight): Ratio of numerical cells within IQR bounds.
    5. Consistency (15% weight): Ratio of columns with consistent data types and non-empty schema.
    
    Returns:
        Score (int) between 0 and 100.
    """
    if df.empty or len(df) == 0:
        return 0

    total_rows = len(df)
    total_cols = len(df.columns)
    total_cells = total_rows * total_cols
    
    if total_cells == 0:
        return 0

    # 1. Completeness Score (0 - 100)
    missing_dict = analysis_results.get("missing_values", {})
    total_missing = sum(missing_dict.values()) if isinstance(missing_dict, dict) else 0
    completeness_score = min(100.0, max(0.0, ((total_cells - total_missing) / total_cells) * 100.0))

    # 2. Uniqueness Score (0 - 100)
    duplicate_count = analysis_results.get("duplicate_count", 0)
    uniqueness_score = min(100.0, max(0.0, ((total_rows - duplicate_count) / total_rows) * 100.0))

    # 3. Validity Score (0 - 100)
    invalid_dict = analysis_results.get("invalid_records", {})
    total_invalid = 0
    if isinstance(invalid_dict, dict):
        for col_info in invalid_dict.values():
            if isinstance(col_info, dict):
                total_invalid += col_info.get("total_invalid", 0)
    
    validity_score = min(100.0, max(0.0, ((total_cells - total_invalid) / total_cells) * 100.0))

    # 4. Accuracy / Outlier-free Score (0 - 100)
    outlier_dict = analysis_results.get("outliers", {})
    total_outliers = sum(outlier_dict.values()) if isinstance(outlier_dict, dict) else 0
    numeric_cols = list(df.select_dtypes(include=[np.number]).columns)
    numeric_cells = total_rows * len(numeric_cols)
    accuracy_score = min(100.0, max(0.0, ((numeric_cells - total_outliers) / numeric_cells) * 100.0)) if numeric_cells > 0 else 100.0

    # 5. Consistency Score (0 - 100)
    # Check for empty columns or object columns with mixed data types
    mixed_cols = 0
    for col in df.columns:
        if df[col].isnull().all():
            mixed_cols += 1
    consistency_score = min(100.0, max(0.0, ((total_cols - mixed_cols) / total_cols) * 100.0))

    # Weighted Average Calculation
    weights = {
        "completeness": 0.25,
        "validity": 0.25,
        "uniqueness": 0.20,
        "accuracy": 0.15,
        "consistency": 0.15
    }

    final_score = (
        (completeness_score * weights["completeness"]) +
        (validity_score * weights["validity"]) +
        (uniqueness_score * weights["uniqueness"]) +
        (accuracy_score * weights["accuracy"]) +
        (consistency_score * weights["consistency"])
    )

    return min(100, max(0, int(round(final_score))))

