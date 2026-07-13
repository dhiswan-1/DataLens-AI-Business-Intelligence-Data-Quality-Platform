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
