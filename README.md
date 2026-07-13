# 🔍 DataLens AI – Business Intelligence & Data Quality Platform

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111.0-009688.svg)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.36.0-FF4B4B.svg)](https://streamlit.io/)
[![OpenRouter API](https://img.shields.io/badge/OpenRouter_API-deepseek%2Fdeepseek--chat-7C3AED.svg)](https://openrouter.ai/)
[![ReportLab](https://img.shields.io/badge/ReportLab-4.2.2-0277BD.svg)](https://www.reportlab.com/)

An end-to-end, enterprise-grade data profiling, automated Pandas data cleaning, visual analytics, and narrative report generation platform. Powered by **FastAPI**, **Streamlit**, **Pandas**, **OpenRouter REST API (`deepseek/deepseek-chat`)**, and **ReportLab**.

---

## 🏗️ System Architecture

```
                                      +------------------------------------+
                                      |  User Interface Dashboard          |
                                      |  (app.py - Streamlit Frontend)     |
                                      +------------------------------------+
                                                         |
                                            HTTP REST API| (FastAPI Client)
                                                         v
                                      +------------------------------------+
                                      |  Backend API Server                |
                                      |  (api.py - FastAPI Gateway)        |
                                      +------------------------------------+
                                                         |
                                                         v
                                      +------------------------------------+
                                      |  SQLite Persistent Store           |
                                      |  (assistant_data.db)               |
                                      +------------------------------------+
                                                         |
                                                         v
                                      +------------------------------------+
                                      |  Data Engine Modules (utils/)      |
                                      |  - quality_score.py (5 dimensions) |
                                      |  - analysis.py (diagnostics)       |
                                      |  - cleaning.py (Pandas operations) |
                                      |  - report_generator.py (PDF)       |
                                      +------------------------------------+
                                          /                            \
                                         /                              \
                                        v                                v
                    +-----------------------+              +---------------------------+
                    | Pandas Processing     |              | OpenRouter REST API       |
                    | Execution Engine      |              | (utils/llm_client.py)     |
                    +-----------------------+              +---------------------------+
```

---

## 🌐 OpenRouter API Key Setup & Configuration

### 1. Environment Variable Setup
Obtain an API key from [OpenRouter Keys](https://openrouter.ai/keys) and configure `.env` in your project root:

```env
OPENROUTER_API_KEY=your_openrouter_api_key_here
OPENROUTER_MODEL=deepseek/deepseek-chat
```

### 2. Supported OpenRouter Models
You can configure any supported OpenRouter model in `.env`:
- `deepseek/deepseek-chat` *(Recommended Default)*
- `meta-llama/llama-3.1-70b-instruct`
- `mistralai/mixtral-8x7b-instruct`
- `anthropic/claude-3.5-sonnet`

### 3. OpenRouter Standalone Verification Script
Run the built-in diagnostic probe script to test connectivity and response output:
```bash
python test_openrouter.py
```

### 4. Sidebar Diagnostics & Live Connection Probe
The Streamlit sidebar displays active connection metrics:
- **Status**: `🟢 Connected` or `🔴 Disconnected`
- **Configured Model**: e.g. `deepseek/deepseek-chat`
- **API Key Status**: `Loaded (sk-or-v1...)`
- **Interactive Probe**: Click `🧪 Test AI Connection` to run an on-demand OpenRouter test.

---

## ⚡ Key Features

1. **Dual Execution Modes**: Streamlit communicates via FastAPI REST calls (`api.py`). If the API backend is offline, Streamlit falls back gracefully to local module execution.
2. **Dynamic 5-Dimension Quality Score**: Computes baseline and post-cleaning scores evaluating *Completeness*, *Validity*, *Consistency*, *Accuracy (IQR Bounds)*, and *Uniqueness*.
3. **Comprehensive Pandas Preprocessing Engine**:
   - **Missing Value Imputation**: Mean, Median, Mode, Forward Fill, Backward Fill, Drop Rows.
   - **Duplicate Handling**: Remove with `keep='first'` or `keep='last'`.
   - **IQR Outliers Strategy**: Flag columns, Cap IQR bounds, or Remove rows.
   - **Text Standardization**: Strip leading/trailing/extra spaces, Title Case, lowercase email addresses.
   - **Date Parsing & Formatting**: Safe parsing to `YYYY-MM-DD`, identifying future or unparseable dates.
   - **Semantic Validation**: Nullify negative ages (>120) and invalid format dates.
4. **Interactive ChatGPT-Style Assistant**: Continuous multi-turn chat powered by Senior Analyst system instructions via OpenRouter REST API.
5. **PDF Report Compilation**: Generates page-numbered PDF files embedded with executive summaries, visual charts, and Before vs. After status diff tables using ReportLab.

---

## 🛠️ Installation & Setup

```bash
# Create virtual environment
python -m venv venv

# Activate on Windows
.\venv\Scripts\activate

# Install requirements
pip install -r requirements.txt
```

---

## 🚀 Running the Platform

### Start Backend API Server
```bash
python api.py
```
*API runs at `http://127.0.0.1:8000` (Interactive Swagger docs available at `http://127.0.0.1:8000/docs`).*

### Start Frontend Streamlit Client
In a new terminal window:
```bash
streamlit run app.py
```
*Launches dashboard interface at `http://localhost:8501`.*

---

## 📡 API Endpoints Specifications

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health/openrouter` | Returns OpenRouter connectivity probe status & model metadata. |
| `POST` | `/upload` | Ingests CSV/Excel dataset, stores file metadata in SQLite. |
| `POST` | `/analyze` | Runs profiling metrics, computes baseline Quality Score. |
| `POST` | `/clean` | Applies Pandas cleaning pipeline, recalculates Quality Score. |
| `POST` | `/report` | Invokes OpenRouter for executive brief & generates ReportLab PDF. |
| `POST` | `/chat` | Handles dataset-aware multi-turn conversational AI. |
| `GET` | `/download` | Streams `original`, `cleaned`, or compiled `report` PDF files. |

---

## 🧪 Running Automated Tests

```bash
pytest tests/
```
