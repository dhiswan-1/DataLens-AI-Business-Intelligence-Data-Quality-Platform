import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pytest
import pandas as pd
import numpy as np
from utils.quality_score import calculate_quality_score
from utils.analysis import analyze_dataset
from utils.cleaning import clean_dataset
from utils.llm_client import LlamaClient
from utils.report_generator import generate_pdf_report

@pytest.fixture
def sample_noisy_df():
    """Generates a synthetic noisy DataFrame containing missing values, duplicates, outliers, and invalid formats."""
    data = {
        "Name": [" Alice ", "Bob", "Charlie", " Alice ", "Bob", "Eve"],
        "Age": [25, -5, 30, 25, -5, 150],
        "Email": ["alice@test.com", "INVALID_EMAIL", "charlie@test.com", "alice@test.com", "INVALID_EMAIL", "eve@domain.com"],
        "Salary": [50000, 60000, 1000000, 50000, 60000, np.nan],
        "Hire_Date": ["2020-01-15", "2029-05-20", "2018-11-01", "2020-01-15", "2029-05-20", "invalid-date"]
    }
    return pd.DataFrame(data)

def test_quality_score_calculation(sample_noisy_df):
    """Verifies baseline quality score calculation."""
    metrics = analyze_dataset(sample_noisy_df)
    score = metrics.get("quality_score_before", 0)
    assert 0 <= score <= 100
    assert metrics["duplicate_count"] == 2
    assert metrics["missing_values"]["Salary"] == 1

def test_pandas_cleaning_pipeline(sample_noisy_df):
    """Verifies that the Pandas cleaning pipeline handles missing values, duplicates, and text casing."""
    options = {
        "impute_missing": {"method": "median", "columns": ["Salary"]},
        "remove_duplicates": True,
        "duplicate_handling": {"action": "remove", "keep": "first"},
        "outliers": {"method": "cap", "columns": ["Salary"]},
        "standardize_text": {"trim": True, "capitalize": "title", "lowercase_emails": True, "columns": ["Name", "Email"]},
        "date_formatting": {"columns": ["Hire_Date"]},
        "sanitize_invalid": True
    }

    cleaned_df, ops, diff = clean_dataset(sample_noisy_df, options)
    metrics_after = analyze_dataset(cleaned_df)

    assert len(cleaned_df) <= len(sample_noisy_df)
    assert cleaned_df["Salary"].isnull().sum() == 0
    assert diff["duplicates_removed"] > 0
    assert len(ops) > 0

def test_openrouter_client_probe():
    """Verifies OpenRouter client initialization, model configuration, and test_connection() probe execution."""
    client = LlamaClient()
    assert client.model_name is not None
    assert client.get_api_key_status() is not None

    connected, message = client.test_connection()
    assert isinstance(connected, bool)
    assert isinstance(message, str)
    assert len(message) > 0

def test_answer_question_chat_history_robustness():
    """Verifies answer_question() with None, malformed list, strings, and valid dicts in chat_history."""
    client = LlamaClient()
    metrics = {"original_rows": 50, "quality_score_before": 80, "missing_values": {"Age": 2}, "duplicate_count": 0}

    # 1. None chat history
    res_none = client.answer_question(metrics, [], "Explain missing values", chat_history=None)
    assert res_none is not None
    assert len(res_none) > 10

    # 2. String/invalid elements in list
    res_invalid = client.answer_question(metrics, [], "Explain duplicates", chat_history=["invalid_str", 123, None])
    assert res_invalid is not None
    assert len(res_invalid) > 10

    # 3. Valid list of dicts
    valid_history = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi! How can I help with your data?"}
    ]
    res_valid = client.answer_question(metrics, ["Imputed nulls"], "Describe this dataset", chat_history=valid_history)
    assert res_valid is not None
    assert len(res_valid) > 10

def test_pdf_report_compilation(sample_noisy_df, tmp_path):
    """Verifies ReportLab PDF generation."""
    metrics = analyze_dataset(sample_noisy_df)
    out_pdf = str(tmp_path / "test_report.pdf")
    chart_paths = {}

    res_path = generate_pdf_report(
        metrics=metrics,
        cleaning_ops=["Removed duplicates", "Imputed null values"],
        ai_explanation="Executive Briefing: Quality issues resolved successfully.",
        chart_paths=chart_paths,
        output_path=out_pdf
    )

    assert os.path.exists(res_path)
    assert os.path.getsize(res_path) > 1000

def test_abbreviation_preservation():
    """Verifies that IT, HR, AI, ML, R&D, QA remain uppercase after Title Case formatting."""
    df = pd.DataFrame({"Dept": ["it", "hr", "ai department", "ml team", "r&d", "qa lead"]})
    options = {
        "standardize_text": {"trim": True, "capitalize": "title", "columns": ["Dept"]}
    }
    cleaned_df, _, _ = clean_dataset(df, options)
    assert cleaned_df["Dept"].iloc[0] == "IT"
    assert cleaned_df["Dept"].iloc[1] == "HR"
    assert cleaned_df["Dept"].iloc[2] == "AI Department"
    assert cleaned_df["Dept"].iloc[3] == "ML Team"
    assert cleaned_df["Dept"].iloc[4] == "R&D"
    assert cleaned_df["Dept"].iloc[5] == "QA Lead"

def test_quality_score_bounded():
    """Verifies quality score always stays bounded between 0 and 100."""
    df_clean = pd.DataFrame({"A": [1, 2, 3], "B": ["a", "b", "c"]})
    m_clean = analyze_dataset(df_clean)
    score_clean = calculate_quality_score(df_clean, m_clean)
    assert 0 <= score_clean <= 100

    df_empty = pd.DataFrame()
    score_empty = calculate_quality_score(df_empty, {})
    assert 0 <= score_empty <= 100

def test_email_and_date_metrics():
    """Verifies emails_modified and dates_converted stats_diff tracking."""
    df = pd.DataFrame({
        "Email": ["BOB@GMAIL.COM", "alice@gmail.com"],
        "Date": ["2022-01-01", "2023-05-10"]
    })
    options = {
        "standardize_text": {"trim": True, "capitalize": None, "lowercase_emails": True, "columns": ["Email"]},
        "date_formatting": {"columns": ["Date"]}
    }
    cleaned_df, ops, diff = clean_dataset(df, options)
    assert "emails_modified" in diff
    assert "dates_converted" in diff
    assert diff["emails_modified"] == 1

def test_new_visualizations(sample_noisy_df):
    """Verifies Department bar chart, Invalid fields bar chart, and Dtype donut chart generation."""
    from utils.visualization import (
        plot_department_distribution, plot_invalid_fields_bar, plot_dtype_distribution
    )
    df_dept = pd.DataFrame({"Department": ["IT", "HR", "IT", "Sales", "Finance"]})
    fig_dept = plot_department_distribution(df_dept)
    assert fig_dept is not None

    inv_records = {"Email": {"total_invalid": 3}, "Age": {"total_invalid": 1}}
    fig_inv = plot_invalid_fields_bar(inv_records)
    assert fig_inv is not None

    fig_dt = plot_dtype_distribution(sample_noisy_df)
    assert fig_dt is not None

def test_edge_cases():
    """Verifies robustness across all dataset edge cases (single-row, single-col, all text, all numbers, clean data)."""
    # 1. Single row
    df_single_row = pd.DataFrame({"Name": ["Alice"], "Age": [30]})
    m_single_row = analyze_dataset(df_single_row)
    assert m_single_row["original_rows"] == 1

    # 2. Single column
    df_single_col = pd.DataFrame({"Salary": [50000, 60000, 70000]})
    m_single_col = analyze_dataset(df_single_col)
    assert len(m_single_col["columns"]) == 1

    # 3. Only text
    df_text_only = pd.DataFrame({"Dept": ["IT", "HR"], "Role": ["Engineer", "Manager"]})
    m_text_only = analyze_dataset(df_text_only)
    assert 0 <= m_text_only["quality_score_before"] <= 100

    # 4. Only numbers
    df_num_only = pd.DataFrame({"A": [1, 2, 3], "B": [10.5, 20.5, 30.5]})
    m_num_only = analyze_dataset(df_num_only)
    assert 0 <= m_num_only["quality_score_before"] <= 100

    # 5. Clean dataset (no missing, no duplicates, no outliers)
    df_perfect = pd.DataFrame({"ID": [1, 2, 3, 4, 5], "Val": [10, 11, 12, 13, 14]})
    m_perfect = analyze_dataset(df_perfect)
    assert m_perfect["duplicate_count"] == 0
    assert sum(m_perfect["missing_values"].values()) == 0

def test_dataset_session_state_reset():
    """Verifies that reset_dataset_session_state correctly clears all dataset-specific session state keys."""
    from app import reset_dataset_session_state
    import streamlit as st

    # Populate session state with Dataset A mock data
    st.session_state["file_id"] = "dataset_a_id"
    st.session_state["raw_df"] = pd.DataFrame({"A": [1, 2]})
    st.session_state["cleaned_df"] = pd.DataFrame({"A": [1, 2]})
    st.session_state["cleaning_completed"] = True
    st.session_state["status_text"] = "Cleaned Successfully"
    st.session_state["metrics_raw"] = {"quality_score_before": 80}
    st.session_state["metrics_cleaned"] = {"quality_score_before": 95}
    st.session_state["metrics"] = {"quality_score_before": 95}
    st.session_state["cleaning_ops"] = ["Removed duplicates"]
    st.session_state["chat_history"] = [{"role": "user", "content": "Question about Dataset A"}]
    st.session_state["ai_summary"] = "Dataset A Narrative Report"

    # Reset
    reset_dataset_session_state()

    # Verify all dataset-specific state is wiped clean
    assert st.session_state["raw_df"] is None
    assert st.session_state["cleaned_df"] is None
    assert st.session_state["metrics_raw"] is None
    assert st.session_state["metrics_cleaned"] is None
    assert st.session_state["metrics"] is None
    assert st.session_state["cleaning_completed"] is False
    assert st.session_state["status_text"] == "Uploaded"
    assert st.session_state["cleaning_ops"] == []
    assert st.session_state["chat_history"] == []
    assert st.session_state["ai_summary"] is None



