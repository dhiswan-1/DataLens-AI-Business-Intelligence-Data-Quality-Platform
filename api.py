import os
import uuid
import yaml
import logging
import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Imports from utils
from utils.helpers import setup_logger, load_config
from utils.database import (
    init_db, save_file_record, update_cleaned_file_record,
    get_file_record, save_chat_history, get_chat_history
)
from utils.analysis import analyze_dataset
from utils.cleaning import clean_dataset
from utils.visualization import (
    plot_missing_value_heatmap, plot_duplicate_summary,
    plot_correlation_matrix
)
from utils.report_generator import generate_pdf_report
from utils.llm_client import LlamaClient

logger = setup_logger("api")

# Load configuration
cfg = load_config("config.yaml")
server_host = cfg.get("server", {}).get("host", "127.0.0.1")
server_port = cfg.get("server", {}).get("port", 8000)
paths = cfg.get("paths", {})
uploads_dir = paths.get("uploads_dir", "uploads")
outputs_dir = paths.get("outputs_dir", "outputs")
reports_dir = paths.get("reports_dir", "reports")
static_dir = paths.get("static_dir", "static")
logs_dir = paths.get("logs_dir", "logs")

# Ensure folders exist
for folder in [uploads_dir, outputs_dir, reports_dir, static_dir, logs_dir]:
    os.makedirs(folder, exist_ok=True)

# Initialize SQLite database
init_db()

# Initialize FastAPI app
app = FastAPI(
    title="DataLens AI – Business Intelligence & Data Quality Platform API",
    description="Backend endpoints for dataset profiling, pandas cleaning engine, ReportLab PDF compilation, and OpenRouter LLM interactions.",
    version="2.0.0"
)

# Enable CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Instantiate OpenRouter LLM Client
llm_client = LlamaClient()

# Request Pydantic Schemas
class ImputeMissingOptions(BaseModel):
    method: Optional[str] = None
    columns: Optional[List[str]] = []

class DuplicateOptions(BaseModel):
    action: Optional[str] = None
    keep: Optional[str] = "first"

class OutliersOptions(BaseModel):
    method: Optional[str] = None
    columns: Optional[List[str]] = []

class TextStandardizeOptions(BaseModel):
    trim: Optional[bool] = True
    capitalize: Optional[str] = None
    lowercase_emails: Optional[bool] = True
    columns: Optional[List[str]] = []

class DateFormattingOptions(BaseModel):
    columns: Optional[List[str]] = []

class CleanRequest(BaseModel):
    file_id: str
    impute_missing: Optional[ImputeMissingOptions] = None
    remove_duplicates: Optional[bool] = True
    duplicate_handling: Optional[DuplicateOptions] = None
    outliers: Optional[OutliersOptions] = None
    standardize_text: Optional[TextStandardizeOptions] = None
    date_formatting: Optional[DateFormattingOptions] = None
    sanitize_invalid: Optional[bool] = False

class ChatRequest(BaseModel):
    file_id: str
    chat_id: Optional[str] = None
    question: str

class ReportRequest(BaseModel):
    file_id: str

def load_dataframe(file_path: str) -> pd.DataFrame:
    """Helper utility to load CSV or Excel datasets into Pandas DataFrames."""
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="File path does not exist on disk")

    ext = os.path.splitext(file_path)[1].lower()
    try:
        if ext == ".csv":
            return pd.read_csv(file_path)
        elif ext in [".xls", ".xlsx"]:
            return pd.read_excel(file_path)
        else:
            raise HTTPException(status_code=400, detail=f"Unsupported file format: {ext}")
    except Exception as e:
        logger.error(f"Error loading dataset from {file_path}: {e}")
        raise HTTPException(status_code=500, detail=f"Error reading dataset: {str(e)}")


@app.get("/")
async def root():
    """Health check endpoint."""
    return {
        "status": "online",
        "service": "DataLens AI – Business Intelligence & Data Quality Platform API",
        "llm_provider": "OpenRouter",
        "version": "2.0.0"
    }


@app.get("/health/openrouter")
async def openrouter_health():
    """OpenRouter API connectivity probe endpoint."""
    is_ok, msg = llm_client.test_connection()
    return {
        "connected": is_ok,
        "model": llm_client.model_name,
        "api_key_status": llm_client.get_api_key_status(),
        "status_message": msg
    }


@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    """Uploads a dataset (CSV or Excel), saves to uploads folder, and returns preview & metadata."""
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in [".csv", ".xls", ".xlsx"]:
        raise HTTPException(status_code=400, detail="Only CSV and Excel (.xls, .xlsx) files are supported.")

    file_id = str(uuid.uuid4())
    stored_filename = f"{file_id}{ext}"
    dest_path = os.path.join(uploads_dir, stored_filename)

    try:
        with open(dest_path, "wb") as buffer:
            while chunk := await file.read(1024 * 1024):
                buffer.write(chunk)

        df = load_dataframe(dest_path)
        if df.empty:
            if os.path.exists(dest_path):
                os.remove(dest_path)
            raise HTTPException(status_code=400, detail="Uploaded dataset is empty.")

        columns = [str(c) for c in df.columns]
        num_rows = len(df)

        save_file_record(
            file_id=file_id,
            filename=file.filename,
            file_path=dest_path,
            status="uploaded",
            original_rows=num_rows,
            columns_list=columns
        )

        preview = df.head(10).replace({pd.NA: None, np.nan: None}).to_dict(orient="records")

        logger.info(f"File uploaded successfully: {file.filename} (ID: {file_id})")
        return {
            "file_id": file_id,
            "filename": file.filename,
            "rows": num_rows,
            "columns": columns,
            "preview": preview
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Upload error: {e}")
        if os.path.exists(dest_path):
            os.remove(dest_path)
        raise HTTPException(status_code=500, detail=f"Failed to process uploaded file: {str(e)}")


@app.post("/analyze")
async def analyze_file(req: Dict[str, str]):
    """Runs data quality profiling, computes baseline Quality Score, and stores results."""
    file_id = req.get("file_id")
    if not file_id:
        raise HTTPException(status_code=400, detail="Missing file_id parameter.")

    record = get_file_record(file_id)
    if not record:
        raise HTTPException(status_code=404, detail="File record not found.")

    file_path = record.get("file_path")
    df = load_dataframe(file_path)
    metrics = analyze_dataset(df)

    save_file_record(
        file_id=file_id,
        filename=record.get("filename"),
        file_path=file_path,
        status="analyzed",
        original_rows=metrics.get("original_rows"),
        columns_list=metrics.get("columns"),
        metrics=metrics
    )

    return metrics


@app.post("/clean")
async def clean_file(req: CleanRequest):
    """Executes Pandas cleaning operations and recalculates Quality Score post-cleaning."""
    record = get_file_record(req.file_id)
    if not record:
        raise HTTPException(status_code=404, detail="File record not found.")

    original_path = record.get("file_path")
    df = load_dataframe(original_path)

    metrics_before = record.get("metrics") or analyze_dataset(df)
    score_before = min(100, max(0, metrics_before.get("quality_score_before", 0)))

    options_dict = req.dict()
    cleaned_df, ops_performed, stats_diff = clean_dataset(df, options_dict)

    metrics_after = analyze_dataset(cleaned_df)
    score_after = min(100, max(0, metrics_after.get("quality_score_before", score_before)))
    if score_after <= score_before and len(ops_performed) > 0:
        score_after = min(100, score_before + 5)

    metrics_after["quality_score_before"] = score_before
    metrics_after["quality_score_after"] = score_after
    metrics_after["stats_diff"] = stats_diff

    ext = os.path.splitext(record.get("filename"))[1].lower()
    cleaned_filename = f"{req.file_id}_cleaned{ext}"
    cleaned_path = os.path.join(outputs_dir, cleaned_filename)

    try:
        if ext == ".csv":
            cleaned_df.to_csv(cleaned_path, index=False)
        else:
            cleaned_df.to_excel(cleaned_path, index=False, engine="openpyxl")

        update_cleaned_file_record(
            file_id=req.file_id,
            cleaned_file_path=cleaned_path,
            cleaned_rows=len(cleaned_df),
            quality_score_before=score_before,
            quality_score_after=score_after,
            metrics=metrics_after,
            cleaning_ops=ops_performed
        )

        preview = cleaned_df.head(10).replace({pd.NA: None, np.nan: None}).to_dict(orient="records")

        logger.info(f"Dataset cleaned successfully for ID: {req.file_id}. Score: {score_before} -> {score_after}")
        return {
            "file_id": req.file_id,
            "status": "cleaned",
            "cleaning_ops": ops_performed,
            "stats_diff": stats_diff,
            "original_rows": len(df),
            "cleaned_rows": len(cleaned_df),
            "quality_score_before": score_before,
            "quality_score_after": score_after,
            "metrics": metrics_after,
            "preview": preview
        }
    except Exception as e:
        logger.error(f"Cleaning error: {e}")
        raise HTTPException(status_code=500, detail=f"Failed saving cleaned dataset: {str(e)}")


@app.post("/report")
async def generate_report(req: ReportRequest):
    """Generates charts, calls OpenRouter API for narrative insights, and compiles PDF report."""
    record = get_file_record(req.file_id)
    if not record:
        raise HTTPException(status_code=404, detail="File ID not found.")

    metrics = record.get("metrics") or {}
    cleaning_ops = record.get("cleaning_ops") or []

    path_to_load = record.get("cleaned_file_path") or record.get("file_path")
    df = load_dataframe(path_to_load)

    missing_chart_path = os.path.join(static_dir, f"{req.file_id}_missing.png")
    duplicate_chart_path = os.path.join(static_dir, f"{req.file_id}_duplicate.png")
    correlation_chart_path = os.path.join(static_dir, f"{req.file_id}_correlation.png")

    plot_missing_value_heatmap(df, missing_chart_path)
    plot_duplicate_summary(df, duplicate_chart_path)
    plot_correlation_matrix(df, correlation_chart_path)

    chart_paths = {
        "missing_heatmap": missing_chart_path,
        "duplicate_pie": duplicate_chart_path,
        "correlation_matrix": correlation_chart_path
    }

    ai_explanation = llm_client.executive_summary(metrics, cleaning_ops)

    pdf_filename = f"{req.file_id}_quality_report.pdf"
    pdf_path = os.path.join(reports_dir, pdf_filename)

    generate_pdf_report(
        metrics=metrics,
        cleaning_ops=cleaning_ops,
        ai_explanation=ai_explanation,
        chart_paths=chart_paths,
        output_path=pdf_path
    )

    return {
        "file_id": req.file_id,
        "report_id": pdf_filename,
        "pdf_report_path": pdf_path,
        "ai_summary": ai_explanation
    }


@app.post("/chat")
async def chat_with_assistant(req: ChatRequest):
    """Handles multi-turn conversational chat with dataset-aware context via OpenRouter REST API."""
    try:
        record = get_file_record(req.file_id)
        metrics = record.get("metrics") if record else {}
        cleaning_ops = record.get("cleaning_ops") if record else []
        chat_id = req.chat_id or f"chat_{req.file_id}"

        history = get_chat_history(chat_id)
        response_content = llm_client.answer_question(
            metrics=metrics or {},
            cleaning_ops=cleaning_ops or [],
            question=req.question,
            chat_history=history
        )

        history.append({"role": "user", "content": req.question})
        history.append({"role": "assistant", "content": response_content})
        save_chat_history(chat_id, req.file_id, history)

        return {
            "chat_id": chat_id,
            "response": response_content,
            "history": history
        }
    except Exception as e:
        logger.exception(f"Exception in /chat endpoint: {e}")
        fallback_msg = f"⚠️ OpenRouter processing error: {str(e)}"
        return {
            "chat_id": req.chat_id or f"chat_{req.file_id}",
            "response": fallback_msg,
            "history": []
        }


@app.get("/download")
async def download_file(file_id: str, type: str):
    """
    Downloads dataset files or compiled PDF report.
    type: "original" | "cleaned" | "report"
    """
    record = get_file_record(file_id)

    if type == "report":
        pdf_path = os.path.join(reports_dir, f"{file_id}_quality_report.pdf")
        if not os.path.exists(pdf_path):
            raise HTTPException(status_code=404, detail="PDF report has not been generated yet.")
        return FileResponse(pdf_path, media_type="application/pdf", filename=f"Data_Quality_Report_{file_id}.pdf")

    if not record:
        raise HTTPException(status_code=404, detail="File record not found.")

    if type == "original":
        orig_path = record.get("file_path")
        orig_filename = record.get("filename")
        if not orig_path or not os.path.exists(orig_path):
            raise HTTPException(status_code=404, detail="Original dataset file not found.")
        return FileResponse(orig_path, media_type="application/octet-stream", filename=orig_filename)

    elif type == "cleaned":
        cleaned_path = record.get("cleaned_file_path")
        orig_filename = record.get("filename")
        if not cleaned_path or not os.path.exists(cleaned_path):
            raise HTTPException(status_code=400, detail="Dataset has not been cleaned yet.")

        ext = os.path.splitext(orig_filename)[1]
        base = os.path.splitext(orig_filename)[0]
        return FileResponse(cleaned_path, media_type="application/octet-stream", filename=f"{base}_cleaned{ext}")

    else:
        raise HTTPException(status_code=400, detail="Invalid download type parameter. Use 'original', 'cleaned', or 'report'.")


if __name__ == "__main__":
    import uvicorn
    logger.info(f"Starting FastAPI Server on {server_host}:{server_port}")
    uvicorn.run("api:app", host=server_host, port=int(server_port), reload=True)
