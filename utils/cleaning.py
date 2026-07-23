import re
import datetime
import pandas as pd
import numpy as np
from typing import Dict, List, Any, Tuple
from utils.helpers import setup_logger

logger = setup_logger("cleaning")

PRESERVED_ABBREVIATIONS = {"IT", "HR", "AI", "ML", "R&D", "QA", "ID", "CEO", "CFO", "CTO", "VP", "PR", "UI", "UX", "BI", "KPI", "ROI"}

def _apply_title_case(val: Any) -> Any:
    if pd.isna(val) or val is None:
        return val
    val_str = str(val)
    if val_str.lower() in ["nan", "none"]:
        return np.nan
    titled = val_str.title()
    pattern = r'\b(' + '|'.join(re.escape(a) for a in sorted(PRESERVED_ABBREVIATIONS, key=len, reverse=True)) + r')\b'
    return re.sub(pattern, lambda m: m.group(0).upper(), titled, flags=re.IGNORECASE)

def clean_dataset(df: pd.DataFrame, options: Dict[str, Any]) -> Tuple[pd.DataFrame, List[str], Dict[str, int]]:
    """
    Applies Pandas transformations based on cleaning options:
    - Imputation: mean, median, mode, ffill, bfill, drop
    - Duplicates: remove with keep='first' | 'last'
    - Outliers: flag, cap (IQR bounds), remove rows
    - Text: trim spaces, strip interior extra spaces, Title Case, lowercase emails
    - Dates: parse safely and format to YYYY-MM-DD
    - Semantic validation: coerce invalid ages/dates/emails to NaN or drop them

    Returns:
        (cleaned_df, cleaning_ops_summary_list, stats_diff_dict)
    """
    cleaned_df = df.copy()
    ops_performed = []
    
    initial_rows = len(df)
    initial_missing = df.isnull().sum().sum()
    initial_duplicates = df.duplicated().sum()
    
    stats_diff = {
        "rows_removed": 0,
        "missing_filled": 0,
        "duplicates_removed": 0,
        "outliers_fixed": 0,
        "emails_modified": 0,
        "emails_standardized": 0,
        "dates_converted": 0,
        "dates_standardized": 0
    }

    # 1. Duplicate Handling
    dup_option = options.get("duplicate_handling", {}) or {}
    if options.get("remove_duplicates") or dup_option.get("action") in ["remove", "keep_first", "keep_last"]:
        keep_val = "first"
        if dup_option.get("keep") == "last" or dup_option.get("action") == "keep_last":
            keep_val = "last"
        
        dups_before = cleaned_df.duplicated().sum()
        cleaned_df = cleaned_df.drop_duplicates(keep=keep_val).reset_index(drop=True)
        stats_diff["duplicates_removed"] = int(dups_before)
        ops_performed.append(f"Removed {dups_before} duplicate rows (keep='{keep_val}').")

    # 2. Text Standardization
    text_opts = options.get("standardize_text", {}) or {}
    text_cols = text_opts.get("columns", [])
    if not text_cols:
        text_cols = list(cleaned_df.select_dtypes(include=[object, "string"]).columns)

    if text_opts.get("trim", True):
        for col in text_cols:
            if col in cleaned_df.columns and cleaned_df[col].dtype == object:
                cleaned_df[col] = cleaned_df[col].astype(str).str.strip().str.replace(r"\s+", " ", regex=True)
                cleaned_df[col] = cleaned_df[col].replace({"nan": np.nan, "None": np.nan})
        ops_performed.append(f"Trimmed whitespace & extra spaces in {len(text_cols)} text column(s).")

    cap_style = text_opts.get("capitalize")
    if cap_style and cap_style != "None":
        for col in text_cols:
            if col in cleaned_df.columns:
                if cap_style == "title":
                    cleaned_df[col] = cleaned_df[col].apply(_apply_title_case)
                elif cap_style == "upper":
                    cleaned_df[col] = cleaned_df[col].astype(str).str.upper()
                elif cap_style == "lower":
                    cleaned_df[col] = cleaned_df[col].astype(str).str.lower()
                cleaned_df[col] = cleaned_df[col].replace({"Nan": np.nan, "NAN": np.nan, "nan": np.nan})
        ops_performed.append(f"Applied {cap_style} casing to text columns (preserved common abbreviations).")

    if text_opts.get("lowercase_emails", True):
        email_cols = [c for c in cleaned_df.columns if "email" in str(c).lower()]
        total_emails_modified = 0
        for col in email_cols:
            before_casing = cleaned_df[col].copy()
            cleaned_df[col] = cleaned_df[col].astype(str).str.lower().str.strip()
            cleaned_df[col] = cleaned_df[col].replace({"nan": np.nan, "none": np.nan})
            changed_mask = (before_casing.fillna("").astype(str) != cleaned_df[col].fillna("").astype(str)) & before_casing.notnull()
            total_emails_modified += int(changed_mask.sum())

        stats_diff["emails_modified"] = total_emails_modified
        stats_diff["emails_standardized"] = total_emails_modified
        if email_cols:
            ops_performed.append(f"Lowercased email formatting across {len(email_cols)} column(s) ({total_emails_modified} record(s) modified).")

    # 3. Outlier Handling (IQR)
    outlier_opts = options.get("outliers", {}) or {}
    outlier_method = outlier_opts.get("method")
    outlier_cols = outlier_opts.get("columns", [])
    if not outlier_cols:
        outlier_cols = list(cleaned_df.select_dtypes(include=[np.number]).columns)

    if outlier_method in ["remove", "cap", "flag"]:
        total_outliers_handled = 0
        for col in outlier_cols:
            if col in cleaned_df.columns and pd.api.types.is_numeric_dtype(cleaned_df[col]):
                q1 = cleaned_df[col].quantile(0.25)
                q3 = cleaned_df[col].quantile(0.75)
                iqr = q3 - q1
                lower_bound = q1 - 1.5 * iqr
                upper_bound = q3 + 1.5 * iqr

                outlier_mask = (cleaned_df[col] < lower_bound) | (cleaned_df[col] > upper_bound)
                num_outliers = outlier_mask.sum()
                total_outliers_handled += num_outliers

                if outlier_method == "remove":
                    cleaned_df = cleaned_df[~outlier_mask].reset_index(drop=True)
                elif outlier_method == "cap":
                    cleaned_df[col] = np.where(cleaned_df[col] < lower_bound, lower_bound, cleaned_df[col])
                    cleaned_df[col] = np.where(cleaned_df[col] > upper_bound, upper_bound, cleaned_df[col])
                elif outlier_method == "flag":
                    cleaned_df[f"{col}_outlier_flag"] = outlier_mask.astype(int)

        stats_diff["outliers_fixed"] = int(total_outliers_handled)
        ops_performed.append(f"Applied outlier strategy '{outlier_method}' to {len(outlier_cols)} numerical column(s).")

    # 4. Date Formatting
    date_opts = options.get("date_formatting", {}) or {}
    date_cols = date_opts.get("columns", [])
    if date_cols:
        dates_converted_count = 0
        for col in date_cols:
            if col in cleaned_df.columns:
                before_dates = cleaned_df[col].copy()
                parsed_dates = pd.to_datetime(cleaned_df[col], errors="coerce")
                cleaned_df[col] = parsed_dates.dt.strftime("%Y-%m-%d")
                converted_mask = (before_dates.fillna("").astype(str) != cleaned_df[col].fillna("").astype(str)) & parsed_dates.notnull()
                dates_converted_count += int(converted_mask.sum())

        stats_diff["dates_converted"] = dates_converted_count
        stats_diff["dates_standardized"] = dates_converted_count
        ops_performed.append(f"Converted {dates_converted_count} date value(s) in {', '.join(date_cols)} to YYYY-MM-DD format.")

    # 5. Semantic Validation & Sanitization
    email_regex = re.compile(r"^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$")
    invalid_email_count = 0
    email_cols_for_validation = [c for c in cleaned_df.columns if "email" in str(c).lower()]
    for col in email_cols_for_validation:
        not_null_series = cleaned_df[col].dropna().astype(str)
        for val in not_null_series:
            val_stripped = val.strip()
            if not val_stripped or not email_regex.match(val_stripped):
                invalid_email_count += 1

    if options.get("sanitize_invalid", False):
        today_str = datetime.date.today().strftime("%Y-%m-%d")
        for col in cleaned_df.columns:
            col_lower = str(col).lower()
            if "age" in col_lower and pd.api.types.is_numeric_dtype(cleaned_df[col]):
                invalid_age_mask = (cleaned_df[col] < 0) | (cleaned_df[col] > 120)
                cleaned_df.loc[invalid_age_mask, col] = np.nan
            elif any(kw in col_lower for kw in ["date", "dob", "birth"]):
                parsed_dts = pd.to_datetime(cleaned_df[col], errors="coerce")
                future_mask = parsed_dts > pd.to_datetime(today_str)
                cleaned_df.loc[future_mask, col] = np.nan
            elif "email" in col_lower:
                for idx, val in cleaned_df[col].items():
                    if pd.notnull(val):
                        val_str = str(val).strip()
                        if not email_regex.match(val_str):
                            cleaned_df.loc[idx, col] = np.nan

        ops_performed.append("Sanitized invalid ages, future dates, and invalid email formats to NaN.")
    elif invalid_email_count > 0:
        ops_performed.append(f"Detected {invalid_email_count} invalid email format(s). Left unchanged because true values cannot be inferred safely.")

    # 6. Missing Value Imputation
    impute_opts = options.get("impute_missing", {}) or {}
    impute_method = impute_opts.get("method")
    impute_cols = impute_opts.get("columns", [])
    if not impute_cols:
        impute_cols = list(cleaned_df.columns)

    if impute_method in ["mean", "median", "mode", "ffill", "bfill", "drop"]:
        missing_before_impute = cleaned_df[impute_cols].isnull().sum().sum()
        for col in impute_cols:
            if col in cleaned_df.columns and cleaned_df[col].isnull().any():
                if impute_method == "mean" and pd.api.types.is_numeric_dtype(cleaned_df[col]):
                    cleaned_df[col] = cleaned_df[col].fillna(cleaned_df[col].mean())
                elif impute_method == "median" and pd.api.types.is_numeric_dtype(cleaned_df[col]):
                    cleaned_df[col] = cleaned_df[col].fillna(cleaned_df[col].median())
                elif impute_method == "mode":
                    mode_val = cleaned_df[col].mode()
                    if not mode_val.empty:
                        cleaned_df[col] = cleaned_df[col].fillna(mode_val[0])
                elif impute_method == "ffill":
                    cleaned_df[col] = cleaned_df[col].ffill()
                elif impute_method == "bfill":
                    cleaned_df[col] = cleaned_df[col].bfill()
                elif impute_method == "drop":
                    cleaned_df = cleaned_df.dropna(subset=[col]).reset_index(drop=True)

        missing_after_impute = cleaned_df[impute_cols].isnull().sum().sum()
        stats_diff["missing_filled"] = int(missing_before_impute - missing_after_impute)
        ops_performed.append(f"Applied missing value imputation '{impute_method}' across selected columns.")

    # Compute final rows removed diff
    stats_diff["rows_removed"] = int(initial_rows - len(cleaned_df))

    return cleaned_df, ops_performed, stats_diff

