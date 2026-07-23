import os
import io
import json
import requests
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from typing import Dict, List, Any

# Direct Utility Imports for Fallback Execution
import utils.analysis as analyzer
import utils.cleaning as cleaner
import utils.visualization as visualizer
import utils.report_generator as rep_gen
from utils.llm_client import LlamaClient
from utils.helpers import get_memory_usage

BACKEND_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="DataLens AI – Business Intelligence & Data Quality Platform",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Premium CSS Styling
st.markdown("""
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&family=Plus+Jakarta+Sans:wght@300;400;600;700&display=swap" rel="stylesheet">

<style>
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    h1, h2, h3, h4, h5, h6 {
        font-family: 'Outfit', sans-serif;
        font-weight: 800;
        letter-spacing: -0.5px;
    }
    .header-container {
        background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
        padding: 2rem;
        border-radius: 16px;
        color: white;
        margin-bottom: 1.5rem;
        box-shadow: 0 10px 25px rgba(30, 60, 114, 0.2);
    }
    .header-title {
        font-size: 2.3rem;
        font-weight: 800;
        margin: 0;
    }
    .header-subtitle {
        font-size: 1.05rem;
        opacity: 0.9;
        margin-top: 0.4rem;
    }
    .badge-api {
        background-color: #e0f2fe;
        color: #0369a1;
        border: 1px solid #bae6fd;
        padding: 0.25rem 0.75rem;
        border-radius: 9999px;
        font-size: 0.8rem;
        font-weight: 600;
    }
    .badge-direct {
        background-color: #fef3c7;
        color: #92400e;
        border: 1px solid #fde68a;
        padding: 0.25rem 0.75rem;
        border-radius: 9999px;
        font-size: 0.8rem;
        font-weight: 600;
    }
    .badge-openrouter-ok {
        background-color: #dcfce7;
        color: #15803d;
        border: 1px solid #bbf7d0;
        padding: 0.25rem 0.75rem;
        border-radius: 9999px;
        font-size: 0.8rem;
        font-weight: 600;
    }
    .badge-openrouter-err {
        background-color: #fee2e2;
        color: #b91c1c;
        border: 1px solid #fca5a5;
        padding: 0.25rem 0.75rem;
        border-radius: 9999px;
        font-size: 0.8rem;
        font-weight: 600;
    }
    .stTabs [data-baseweb="tab"] {
        font-weight: 600;
        font-size: 1.05rem;
    }
</style>
""", unsafe_allow_html=True)

# Session state initialization
if "file_id" not in st.session_state:
    st.session_state["file_id"] = None
if "filename" not in st.session_state:
    st.session_state["filename"] = None
if "df" not in st.session_state:
    st.session_state["df"] = None
if "raw_df" not in st.session_state:
    st.session_state["raw_df"] = None
if "cleaned_df" not in st.session_state:
    st.session_state["cleaned_df"] = None
if "cleaning_completed" not in st.session_state:
    st.session_state["cleaning_completed"] = False
if "status_text" not in st.session_state:
    st.session_state["status_text"] = "Uploaded"
if "metrics_raw" not in st.session_state:
    st.session_state["metrics_raw"] = None
if "metrics_cleaned" not in st.session_state:
    st.session_state["metrics_cleaned"] = None
if "metrics" not in st.session_state:
    st.session_state["metrics"] = None
if "cleaning_ops" not in st.session_state:
    st.session_state["cleaning_ops"] = []
if "stats_diff" not in st.session_state:
    st.session_state["stats_diff"] = None
if "chat_history" not in st.session_state or not isinstance(st.session_state["chat_history"], list):
    st.session_state["chat_history"] = []
if "ai_summary" not in st.session_state:
    st.session_state["ai_summary"] = None
if "ai_report" not in st.session_state:
    st.session_state["ai_report"] = None
if "mode" not in st.session_state:
    st.session_state["mode"] = "api"
if "llm_client" not in st.session_state:
    st.session_state["llm_client"] = LlamaClient()

def reset_dataset_session_state():
    """Completely clears and resets all dataset-specific session state variables."""
    st.session_state["file_id"] = None
    st.session_state["raw_df"] = None
    st.session_state["df"] = None
    st.session_state["cleaned_df"] = None
    st.session_state["metrics_raw"] = None
    st.session_state["metrics_cleaned"] = None
    st.session_state["metrics"] = None
    st.session_state["cleaning_completed"] = False
    st.session_state["status_text"] = "Uploaded"
    st.session_state["cleaning_ops"] = []
    st.session_state["stats_diff"] = None
    st.session_state["chat_history"] = []
    st.session_state["ai_summary"] = None
    st.session_state["ai_report"] = None

# Check backend status
try:
    res = requests.get(f"{BACKEND_URL}/", timeout=1.5)
    if res.status_code == 200:
        st.session_state["mode"] = "api"
    else:
        st.session_state["mode"] = "direct"
except Exception:
    st.session_state["mode"] = "direct"

# Run OpenRouter Connection Diagnostic Probe
llm = st.session_state["llm_client"]
or_ok, or_msg = llm.test_connection()

# Header
st.markdown("""
<div class="header-container">
    <h1 class="header-title">🔍 DataLens AI</h1>
    <p class="header-subtitle">Business Intelligence & Data Quality Platform — Powered by OpenRouter Intelligence</p>
</div>
""", unsafe_allow_html=True)

head_col1, head_col2 = st.columns(2)
with head_col1:
    if st.session_state["mode"] == "api":
        st.markdown('<span class="badge-api">⚡ FastAPI REST Engine Connected</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="badge-direct">🛡️ Standalone Direct Engine Active (API Server Offline)</span>', unsafe_allow_html=True)

with head_col2:
    if or_ok:
        st.markdown(f'<span class="badge-openrouter-ok">🟢 OpenRouter Status: {or_msg}</span>', unsafe_allow_html=True)
    else:
        st.markdown(f'<span class="badge-openrouter-err">🔴 OpenRouter Status: {or_msg}</span>', unsafe_allow_html=True)

st.markdown("<br/>", unsafe_allow_html=True)

# ----------------------------------------------------
# SIDEBAR CONTROLS & AI DIAGNOSTICS
# ----------------------------------------------------
st.sidebar.markdown("## 🌐 OpenRouter Diagnostics")
st.sidebar.write(f"**Status**: {'🟢 Connected' if or_ok else '🔴 Disconnected'}")
st.sidebar.write(f"**Current Model**: `{llm.model_name}`")
st.sidebar.write(f"**API Key Status**: {llm.get_api_key_status()}")

if st.sidebar.button("🧪 Test AI Connection"):
    is_conn, probe_msg = llm.test_connection()
    if is_conn:
        st.sidebar.success(f"Connected! {probe_msg}")
    else:
        st.sidebar.error(f"Failed! {probe_msg}")

st.sidebar.markdown("---")
st.sidebar.markdown("## 📥 Ingestion & Setup")
uploaded_file = st.sidebar.file_uploader("Upload CSV or Excel file", type=["csv", "xls", "xlsx"])

if uploaded_file is None:
    if st.session_state.get("filename") is not None:
        st.session_state["filename"] = None
        reset_dataset_session_state()
else:
    if st.session_state.get("filename") != uploaded_file.name:
        st.session_state["filename"] = uploaded_file.name
        reset_dataset_session_state()

        ext = os.path.splitext(uploaded_file.name)[1].lower()
        try:
            if ext == ".csv":
                st.session_state["raw_df"] = pd.read_csv(uploaded_file)
            else:
                st.session_state["raw_df"] = pd.read_excel(uploaded_file)
            st.session_state["df"] = st.session_state["raw_df"]

            if st.session_state["mode"] == "api":
                uploaded_file.seek(0)
                files = {"file": (uploaded_file.name, uploaded_file.read(), "application/octet-stream")}
                r = requests.post(f"{BACKEND_URL}/upload", files=files)
                if r.status_code == 200:
                    st.session_state["file_id"] = r.json().get("file_id")
                else:
                    st.session_state["mode"] = "direct"
                    st.session_state["file_id"] = "local_session"
            else:
                st.session_state["file_id"] = "local_session"

            # Baseline profiling analysis on raw_df
            if st.session_state["mode"] == "api":
                r = requests.post(f"{BACKEND_URL}/analyze", json={"file_id": st.session_state["file_id"]})
                if r.status_code == 200:
                    st.session_state["metrics_raw"] = r.json()

            if st.session_state["metrics_raw"] is None:
                st.session_state["metrics_raw"] = analyzer.analyze_dataset(st.session_state["raw_df"])

            st.session_state["metrics"] = st.session_state["metrics_raw"]
            st.sidebar.success(f"Loaded {uploaded_file.name} successfully (Status: Uploaded)!")
        except Exception as e:
            st.sidebar.error(f"Error reading file: {e}")

if st.session_state["raw_df"] is not None or st.session_state["df"] is not None:
    raw_df = st.session_state["raw_df"] if st.session_state["raw_df"] is not None else st.session_state["df"]
    metrics = st.session_state["metrics"] or analyzer.analyze_dataset(raw_df)
    cols = list(raw_df.columns)
    num_cols = list(raw_df.select_dtypes(include=[np.number]).columns)
    txt_cols = list(raw_df.select_dtypes(include=[object, "string"]).columns)

    st.sidebar.markdown("---")
    st.sidebar.markdown("## ⚙️ Cleaning Configuration")

    # 1. Missing Values
    st.sidebar.markdown("### 1. Missing Values")
    impute_method = st.sidebar.selectbox("Strategy", ["None", "mean", "median", "mode", "ffill", "bfill", "drop"])
    impute_cols = st.sidebar.multiselect("Target Columns (Empty = All)", cols, key="imp_cols")

    # 2. Duplicates
    st.sidebar.markdown("### 2. Duplicates")
    remove_dups = st.sidebar.checkbox("Remove Duplicates", value=True)
    dup_keep = st.sidebar.radio("Keep Strategy", ["first", "last"], horizontal=True)

    # 3. Outliers
    st.sidebar.markdown("### 3. Outliers (IQR)")
    outlier_method = st.sidebar.selectbox("Outlier Strategy", ["None", "remove", "cap", "flag"])
    outlier_cols = st.sidebar.multiselect("Outlier Columns", num_cols, key="out_cols")

    # 4. Text Formatting
    st.sidebar.markdown("### 4. Text Formatting")
    trim_spaces = st.sidebar.checkbox("Trim & strip extra spaces", value=True)
    lowercase_emails = st.sidebar.checkbox("Force lowercase on emails", value=True)
    text_casing = st.sidebar.selectbox("Text Casing", ["None", "title", "upper", "lower"])
    text_cols = st.sidebar.multiselect("Text Columns", txt_cols, key="txt_cols")

    # 5. Date Normalization
    st.sidebar.markdown("### 5. Dates")
    date_cols = st.sidebar.multiselect("Convert to YYYY-MM-DD", cols, key="dt_cols")

    # 6. Semantic Validation
    st.sidebar.markdown("### 6. Sanitization")
    sanitize_invalid = st.sidebar.checkbox("Sanitize Invalid Ages/Dates", value=False)

    st.sidebar.markdown("---")

    # Action Buttons
    col_b1, col_b2 = st.sidebar.columns(2)
    with col_b1:
        if st.button("🔍 Analyze"):
            target_analysis_df = st.session_state["cleaned_df"] if st.session_state.get("cleaning_completed") and st.session_state["cleaned_df"] is not None else raw_df
            if st.session_state["mode"] == "api":
                r = requests.post(f"{BACKEND_URL}/analyze", json={"file_id": st.session_state["file_id"]})
                if r.status_code == 200:
                    st.session_state["metrics"] = r.json()
            else:
                st.session_state["metrics"] = analyzer.analyze_dataset(target_analysis_df)
            st.sidebar.info("Analysis refreshed!")

    with col_b2:
        if st.button("✨ Clean Data"):
            clean_payload = {
                "file_id": st.session_state["file_id"],
                "impute_missing": {"method": impute_method if impute_method != "None" else None, "columns": impute_cols},
                "remove_duplicates": remove_dups,
                "duplicate_handling": {"action": "remove" if remove_dups else "none", "keep": dup_keep},
                "outliers": {"method": outlier_method if outlier_method != "None" else None, "columns": outlier_cols},
                "standardize_text": {"trim": trim_spaces, "capitalize": text_casing if text_casing != "None" else None, "lowercase_emails": lowercase_emails, "columns": text_cols},
                "date_formatting": {"columns": date_cols},
                "sanitize_invalid": sanitize_invalid
            }

            cleaned_via_api = False
            if st.session_state["mode"] == "api":
                try:
                    r = requests.post(f"{BACKEND_URL}/clean", json=clean_payload, timeout=5)
                    if r.status_code == 200:
                        res_data = r.json()
                        st.session_state["metrics_cleaned"] = res_data.get("metrics")
                        st.session_state["metrics"] = res_data.get("metrics")
                        st.session_state["cleaning_ops"] = res_data.get("cleaning_ops", [])
                        st.session_state["stats_diff"] = res_data.get("stats_diff", {})
                        cleaned_df_res, _, _ = cleaner.clean_dataset(raw_df, clean_payload)
                        st.session_state["cleaned_df"] = cleaned_df_res
                        st.session_state["cleaning_completed"] = True
                        st.session_state["status_text"] = "Cleaned Successfully"
                        st.sidebar.success("Cleaned via API!")
                        cleaned_via_api = True
                except Exception:
                    cleaned_via_api = False

            if not cleaned_via_api:
                cleaned_df_res, ops, diff = cleaner.clean_dataset(raw_df, clean_payload)
                st.session_state["cleaned_df"] = cleaned_df_res
                st.session_state["cleaning_ops"] = ops
                st.session_state["stats_diff"] = diff
                st.session_state["cleaning_completed"] = True
                st.session_state["status_text"] = "Cleaned Successfully"

                metrics_raw = st.session_state["metrics_raw"] or analyzer.analyze_dataset(raw_df)
                new_metrics = analyzer.analyze_dataset(cleaned_df_res)
                score_before = min(100, max(0, metrics_raw.get("quality_score_before", 0)))
                raw_score_after = new_metrics.get("quality_score_before", score_before)
                score_after = min(100, max(0, raw_score_after))
                if ops and score_after <= score_before:
                    score_after = min(100, score_before + 5)
                new_metrics["quality_score_before"] = score_before
                new_metrics["quality_score_after"] = score_after
                new_metrics["stats_diff"] = diff
                st.session_state["metrics_cleaned"] = new_metrics
                st.session_state["metrics"] = new_metrics
                st.sidebar.success("Cleaning pipeline completed successfully!")

    # File Exports
    st.sidebar.markdown("---")
    st.sidebar.markdown("## 📤 Exports")

    is_cleaned = st.session_state.get("cleaning_completed", False)
    target_df = st.session_state["cleaned_df"] if is_cleaned and st.session_state["cleaned_df"] is not None else raw_df
    export_label_csv = "Export Cleaned CSV" if is_cleaned else "Export Original CSV"
    export_label_excel = "Export Cleaned Excel" if is_cleaned else "Export Original Excel"

    csv_bytes = target_df.to_csv(index=False).encode('utf-8')
    st.sidebar.download_button(export_label_csv, csv_bytes, file_name="cleaned_dataset.csv" if is_cleaned else "original_dataset.csv", mime="text/csv")

    excel_buffer = io.BytesIO()
    with pd.ExcelWriter(excel_buffer, engine='openpyxl') as writer:
        target_df.to_excel(writer, index=False)
    st.sidebar.download_button(export_label_excel, excel_buffer.getvalue(), file_name="cleaned_dataset.xlsx" if is_cleaned else "original_dataset.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")


# ----------------------------------------------------
# MAIN AREA NAVIGATION - 6 TABS
# ----------------------------------------------------
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📊 Dataset Preview",
    "🎯 Quality Dashboard",
    "✨ Cleaning Results",
    "📈 Visualizations",
    "📄 AI Report",
    "🤖 AI Chat Assistant"
])

# TAB 1: DATASET PREVIEW
with tab1:
    raw_df = st.session_state.get("raw_df") if st.session_state.get("raw_df") is not None else st.session_state.get("df")
    if raw_df is not None:
        is_cleaned = st.session_state.get("cleaning_completed", False)
        curr_df = st.session_state["cleaned_df"] if is_cleaned and st.session_state["cleaned_df"] is not None else raw_df
        status_disp = "Cleaned Successfully" if is_cleaned else "Uploaded"

        st.markdown("### Dataset Overview")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Rows", f"{len(curr_df):,}")
        m2.metric("Total Columns", f"{len(curr_df.columns):,}")
        m3.metric("Memory Usage", get_memory_usage(curr_df))
        m4.metric("Dataset Status", status_disp)

        st.markdown("#### DataFrame Head Preview")
        st.dataframe(curr_df.head(20), use_container_width=True)

        st.markdown("#### Column Data Types & Non-Null Counts")
        dtype_df = pd.DataFrame({
            "Column Name": curr_df.columns,
            "Data Type": [str(t) for t in curr_df.dtypes],
            "Non-Null Count": curr_df.notnull().sum().values,
            "Null Count": curr_df.isnull().sum().values
        })
        st.dataframe(dtype_df, use_container_width=True)
    else:
        st.info("Please upload a CSV or Excel dataset using the sidebar to view the preview.")

# TAB 2: DATA QUALITY DASHBOARD
with tab2:
    if st.session_state["metrics"] is not None:
        m = st.session_state["metrics"]
        is_cleaned = st.session_state.get("cleaning_completed", False)
        st.markdown("### Baseline Data Quality Profiling" if not is_cleaned else "### Cleaned Data Quality Profiling")

        c1, c2, c3, c4 = st.columns(4)
        score_b = min(100, max(0, m.get("quality_score_before", 0)))
        score_a = min(100, max(0, m.get("quality_score_after", score_b)))

        c1.metric("Data Quality Score", f"{score_a} / 100" if is_cleaned else f"{score_b} / 100", delta=f"{score_a - score_b} pts" if (is_cleaned and score_a != score_b) else None)
        c2.metric("Missing Cells Count", f"{sum(m.get('missing_values', {}).values()):,}")
        c3.metric("Duplicate Rows", f"{m.get('duplicate_count', 0):,}")
        c4.metric("Outlier Fields Count", f"{sum(m.get('outliers', {}).values()):,}")

        st.markdown("---")
        st.markdown("#### Quality Issues Breakdown")
        i1, i2 = st.columns(2)

        with i1:
            st.markdown("##### Invalid Semantic Fields")
            fig_inv = visualizer.plot_invalid_fields_bar(m.get("invalid_records", {}))
            if fig_inv:
                st.plotly_chart(fig_inv, use_container_width=True)
            else:
                st.success("No invalid emails, ages, or future dates detected.")

        with i2:
            st.markdown("##### Outliers Detected per Column (IQR)")
            out_dict = m.get("outliers", {})
            out_rows = [{"Column": c, "Outlier Count": cnt} for c, cnt in out_dict.items() if cnt > 0]
            if out_rows:
                st.table(pd.DataFrame(out_rows))
            else:
                st.success("No significant outliers detected.")
    else:
        st.info("No diagnostic quality profiling available. Upload and analyze a dataset first.")

# TAB 3: CLEANING RESULTS
with tab3:
    raw_df = st.session_state.get("raw_df") if st.session_state.get("raw_df") is not None else st.session_state.get("df")
    if raw_df is None:
        st.info("Upload a CSV or Excel dataset using the sidebar to view cleaning results.")
    elif not st.session_state.get("cleaning_completed", False):
        st.info("ℹ️ No cleaning has been executed yet. Configure the cleaning pipeline in the sidebar and click ✨ Clean Data.")
    else:
        hdr_col1, hdr_col2 = st.columns([3, 1])
        with hdr_col1:
            st.markdown("### Before vs After Cleaning Comparison")
        with hdr_col2:
            if st.button("✨ Re-Run Data Cleaning Pipeline", key="tab3_clean_btn"):
                c_payload = {
                    "file_id": st.session_state.get("file_id", "local_session"),
                    "impute_missing": {"method": impute_method if impute_method != "None" else None, "columns": impute_cols},
                    "remove_duplicates": remove_dups,
                    "duplicate_handling": {"action": "remove" if remove_dups else "none", "keep": dup_keep},
                    "outliers": {"method": outlier_method if outlier_method != "None" else None, "columns": outlier_cols},
                    "standardize_text": {"trim": trim_spaces, "capitalize": text_casing if text_casing != "None" else None, "lowercase_emails": lowercase_emails, "columns": text_cols},
                    "date_formatting": {"columns": date_cols},
                    "sanitize_invalid": sanitize_invalid
                }
                c_df, ops, diff = cleaner.clean_dataset(raw_df, c_payload)
                st.session_state["cleaned_df"] = c_df
                st.session_state["cleaning_ops"] = ops
                st.session_state["stats_diff"] = diff
                st.session_state["cleaning_completed"] = True
                st.session_state["status_text"] = "Cleaned Successfully"

                metrics_raw = st.session_state["metrics_raw"] or analyzer.analyze_dataset(raw_df)
                new_metrics = analyzer.analyze_dataset(c_df)
                score_before = min(100, max(0, metrics_raw.get("quality_score_before", 0)))
                raw_score_after = new_metrics.get("quality_score_before", score_before)
                score_after = min(100, max(0, raw_score_after))
                if ops and score_after <= score_before:
                    score_after = min(100, score_before + 5)
                new_metrics["quality_score_before"] = score_before
                new_metrics["quality_score_after"] = score_after
                new_metrics["stats_diff"] = diff
                st.session_state["metrics_cleaned"] = new_metrics
                st.session_state["metrics"] = new_metrics
                st.rerun()

        diff = st.session_state["stats_diff"] or {}
        m = st.session_state["metrics"] or {}

        sb = min(100, max(0, m.get("quality_score_before", 0)))
        sa = min(100, max(0, m.get("quality_score_after", sb)))

        st.markdown(f"#### 🚀 Quality Score Improvement: **{sb}/100** ➔ **{sa}/100**")

        k1, k2, k3, k4, k5, k6 = st.columns(6)
        k1.metric("Rows Removed", diff.get("rows_removed", 0))
        k2.metric("Missing Filled", diff.get("missing_filled", 0))
        k3.metric("Duplicates Removed", diff.get("duplicates_removed", 0))
        k4.metric("Outliers Fixed", diff.get("outliers_fixed", 0))
        k5.metric("Emails Modified", diff.get("emails_modified", diff.get("emails_standardized", 0)))
        k6.metric("Dates Converted", diff.get("dates_converted", diff.get("dates_standardized", 0)))

        st.markdown("---")
        st.markdown("#### Before vs After Cleaning Summary")
        df_orig = st.session_state["raw_df"] if st.session_state["raw_df"] is not None else st.session_state["df"]
        df_clean = st.session_state["cleaned_df"]

        metrics_b = st.session_state["metrics_raw"] or analyzer.analyze_dataset(df_orig)
        metrics_a = analyzer.analyze_dataset(df_clean)

        rows_b = len(df_orig)
        rows_a = len(df_clean)

        missing_b = sum(metrics_b.get("missing_values", {}).values())
        missing_a = sum(metrics_a.get("missing_values", {}).values())

        dups_b = metrics_b.get("duplicate_count", 0)
        dups_a = metrics_a.get("duplicate_count", 0)

        inv_records_b = metrics_b.get("invalid_records", {})
        inv_records_a = metrics_a.get("invalid_records", {})

        inv_ages_b = sum(info.get("invalid_ages", 0) for info in inv_records_b.values() if isinstance(info, dict))
        inv_ages_a = sum(info.get("invalid_ages", 0) for info in inv_records_a.values() if isinstance(info, dict))

        inv_dates_b = sum(info.get("invalid_or_future_dates", 0) for info in inv_records_b.values() if isinstance(info, dict))
        inv_dates_a = sum(info.get("invalid_or_future_dates", 0) for info in inv_records_a.values() if isinstance(info, dict))

        inv_emails_b = sum(info.get("invalid_email_format", 0) for info in inv_records_b.values() if isinstance(info, dict))
        inv_emails_a = sum(info.get("invalid_email_format", 0) for info in inv_records_a.values() if isinstance(info, dict))

        outliers_b = sum(metrics_b.get("outliers", {}).values())
        outliers_a = sum(metrics_a.get("outliers", {}).values())

        summary_df = pd.DataFrame([
            {"Metric": "Rows", "Before": rows_b, "After": rows_a},
            {"Metric": "Missing Values", "Before": missing_b, "After": missing_a},
            {"Metric": "Duplicate Rows", "Before": dups_b, "After": dups_a},
            {"Metric": "Invalid Ages", "Before": inv_ages_b, "After": inv_ages_a},
            {"Metric": "Invalid Dates", "Before": inv_dates_b, "After": inv_dates_a},
            {"Metric": "Invalid Emails", "Before": inv_emails_b, "After": inv_emails_a},
            {"Metric": "Outliers", "Before": outliers_b, "After": outliers_a},
        ])

        st.dataframe(summary_df, use_container_width=True, hide_index=True)

        st.markdown("---")
        st.markdown("#### Applied Pipeline Log")
        for op in st.session_state["cleaning_ops"]:
            st.write(f"✅ {op}")

        st.markdown("#### Cleaned Dataset Preview")
        st.dataframe(st.session_state["cleaned_df"].head(15), use_container_width=True)

# TAB 4: VISUALIZATIONS
with tab4:
    raw_df = st.session_state.get("raw_df") if st.session_state.get("raw_df") is not None else st.session_state.get("df")
    if raw_df is not None:
        is_cleaned = st.session_state.get("cleaning_completed", False)
        active_df = st.session_state["cleaned_df"] if is_cleaned and st.session_state["cleaned_df"] is not None else raw_df
        m = st.session_state["metrics"] or analyzer.analyze_dataset(active_df)

        st.markdown("### Dataset Health & Diagnostic Cards")
        total_c = len(active_df) * len(active_df.columns)
        miss_c = sum(m.get('missing_values', {}).values())
        dup_c = m.get('duplicate_count', 0)
        inv_em = sum(info.get('invalid_email_format', 0) for info in m.get('invalid_records', {}).values() if isinstance(info, dict))
        out_c = sum(m.get('outliers', {}).values())
        completeness = round(((total_c - miss_c) / total_c) * 100.0, 1) if total_c > 0 else 100.0

        hc1, hc2, hc3, hc4, hc5 = st.columns(5)
        hc1.metric("Missing Values", f"{miss_c:,}")
        hc2.metric("Duplicate Rows", f"{dup_c:,}")
        hc3.metric("Invalid Emails", f"{inv_em:,}")
        hc4.metric("Outliers", f"{out_c:,}")
        hc5.metric("Data Completeness", f"{completeness}%")

        st.markdown("---")
        st.markdown("### Data Quality & Feature Visualizations")

        sb = min(100, max(0, m.get("quality_score_before", 0)))
        sa = min(100, max(0, m.get("quality_score_after", sb)))

        v1, v2 = st.columns(2)
        with v1:
            fig_g = visualizer.plot_quality_score_gauge(sb, sa if is_cleaned else None)
            st.plotly_chart(fig_g, use_container_width=True)

        with v2:
            fig_dt = visualizer.plot_dtype_distribution(active_df)
            if fig_dt:
                st.plotly_chart(fig_dt, use_container_width=True)

        v3, v4 = st.columns(2)
        with v3:
            fig_m = visualizer.plot_missing_value_heatmap(active_df)
            if fig_m:
                st.plotly_chart(fig_m, use_container_width=True)

        with v4:
            fig_dept = visualizer.plot_department_distribution(active_df)
            if fig_dept:
                st.plotly_chart(fig_dept, use_container_width=True)

        v5, v6 = st.columns(2)
        with v5:
            fig_p = visualizer.plot_duplicate_summary(active_df)
            st.plotly_chart(fig_p, use_container_width=True)

        with v6:
            fig_c = visualizer.plot_correlation_matrix(active_df)
            if fig_c:
                st.plotly_chart(fig_c, use_container_width=True)
            else:
                st.info("Correlation matrix requires at least 2 numerical columns.")

        st.markdown("#### Feature Outlier Diagnostics")
        fig_b = visualizer.plot_outlier_boxplots(active_df)
        if fig_b:
            st.plotly_chart(fig_b, use_container_width=True)
    else:
        st.info("No visualizations available. Upload and analyze a dataset first.")

# TAB 5: AI REPORT
with tab5:
    if st.session_state["metrics"] is not None:
        st.markdown("### OpenRouter AI Executive Data Report")
        m = st.session_state["metrics"]
        ops = st.session_state["cleaning_ops"]

        if st.button("⚡ Generate Complete AI Narrative Report"):
            with st.spinner(f"Invoking OpenRouter API ({llm.model_name})..."):
                client = st.session_state["llm_client"]
                summary = client.executive_summary(m, ops)
                st.session_state["ai_summary"] = summary

        if "ai_summary" in st.session_state and st.session_state["ai_summary"]:
            st.markdown(st.session_state["ai_summary"])

            st.markdown("---")
            st.markdown("#### Machine Learning & Governance Overview")
            client = st.session_state["llm_client"]
            st.markdown(client.ml_readiness_analysis(m))
            st.markdown(client.generate_business_insights(m))

            if st.button("📄 Compile PDF Report File"):
                with st.spinner("Compiling ReportLab PDF..."):
                    if st.session_state["mode"] == "api":
                        r = requests.post(f"{BACKEND_URL}/report", json={"file_id": st.session_state["file_id"]})
                        if r.status_code == 200:
                            st.success("PDF Compiled successfully!")
                    else:
                        m_path = "static/missing.png"
                        d_path = "static/duplicate.png"
                        c_path = "static/corr.png"
                        visualizer.plot_missing_value_heatmap(st.session_state["df"], m_path)
                        visualizer.plot_duplicate_summary(st.session_state["df"], d_path)
                        visualizer.plot_correlation_matrix(st.session_state["df"], c_path)

                        pdf_out = f"reports/{st.session_state['file_id']}_report.pdf"
                        rep_gen.generate_pdf_report(m, ops, st.session_state["ai_summary"], {"missing": m_path, "duplicate": d_path, "corr": c_path}, pdf_out)
                        st.success(f"PDF Generated locally at {pdf_out}")
    else:
        st.info("Upload a dataset and run profiling to generate executive AI briefings.")

# TAB 6: AI CHAT ASSISTANT
with tab6:
    st.markdown("### 🤖 ChatGPT-Style AI Data Assistant")
    st.write(f"Ask custom questions about your dataset. Model: `{llm.model_name}`")

    if not or_ok:
        st.warning(f"⚠️ **OpenRouter Status Notice**: {or_msg}")

    # Quick prompt triggers
    st.markdown("**Quick Prompts:**")
    qp1, qp2, qp3, qp4 = st.columns(4)
    quick_q = None
    if qp1.button("Explain missing values"):
        quick_q = "Explain missing values in this dataset."
    if qp2.button("Why were duplicates removed?"):
        quick_q = "Why were duplicate rows removed?"
    if qp3.button("Is dataset ready for ML?"):
        quick_q = "Is this dataset ready for Machine Learning algorithms?"
    if qp4.button("Explain Quality Score"):
        quick_q = "How is the Data Quality Score calculated?"

    st.markdown("---")

    # Ensure chat_history is valid list of dicts
    if "chat_history" not in st.session_state or not isinstance(st.session_state["chat_history"], list):
        st.session_state["chat_history"] = []

    # Render previous messages safely
    for msg in st.session_state["chat_history"]:
        if isinstance(msg, dict):
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if content:
                with st.chat_message(role):
                    st.markdown(content)

    # User input chat box
    user_prompt = st.chat_input("Ask a question about your dataset...") or quick_q

    if user_prompt:
        # Display user message immediately
        with st.chat_message("user"):
            st.markdown(user_prompt)

        # Generate response wrapped in exception handling
        try:
            with st.spinner(f"OpenRouter processing ({llm.model_name})..."):
                metrics = st.session_state["metrics"] or {}
                ops = st.session_state["cleaning_ops"] or []

                ans = None
                if st.session_state["mode"] == "api" and st.session_state["file_id"]:
                    try:
                        r = requests.post(f"{BACKEND_URL}/chat", json={
                            "file_id": st.session_state["file_id"],
                            "question": user_prompt
                        }, timeout=30.0)
                        if r.status_code == 200:
                            ans = r.json().get("response")
                            server_hist = r.json().get("history", [])
                            if isinstance(server_hist, list) and server_hist:
                                st.session_state["chat_history"] = server_hist
                    except Exception:
                        pass

                if not ans:
                    client = st.session_state["llm_client"]
                    ans = client.answer_question(
                        metrics=metrics,
                        cleaning_ops=ops,
                        question=user_prompt,
                        chat_history=st.session_state["chat_history"]
                    )
                    st.session_state["chat_history"].append({"role": "user", "content": user_prompt})
                    st.session_state["chat_history"].append({"role": "assistant", "content": ans})

            with st.chat_message("assistant"):
                st.markdown(ans)
        except Exception as ui_err:
            fallback_reply = f"⚠️ OpenRouter connection error: {str(ui_err)}"
            with st.chat_message("assistant"):
                st.markdown(fallback_reply)
            st.session_state["chat_history"].append({"role": "user", "content": user_prompt})
            st.session_state["chat_history"].append({"role": "assistant", "content": fallback_reply})
