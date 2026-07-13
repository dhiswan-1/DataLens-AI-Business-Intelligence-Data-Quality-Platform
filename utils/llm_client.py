import os
import time
import json
import logging
import requests
from typing import Dict, List, Any, Optional, Tuple
from dotenv import load_dotenv
from utils.helpers import setup_logger, load_config

logger = setup_logger("llm_client")

# Load environment variables
try:
    load_dotenv(override=True)
except Exception:
    pass

class LlamaClient:
    """Official OpenRouter REST API client for data quality analysis, recommendations, and dataset-aware chat."""

    def __init__(self, config_path: str = "config.yaml"):
        self.config_path = config_path
        self.config = load_config(config_path)
        or_cfg = self.config.get("openrouter", {})

        self.api_url = or_cfg.get("api_url", "https://openrouter.ai/api/v1/chat/completions")
        self.model_name = (os.getenv("OPENROUTER_MODEL") or or_cfg.get("model") or "deepseek/deepseek-chat").strip()
        self.api_key = (os.getenv("OPENROUTER_API_KEY") or "").strip()
        self.temperature = float(or_cfg.get("temperature", 0.2))
        self.timeout = float(or_cfg.get("timeout", 45.0))
        self.client_enabled = False
        self.last_error_reason = None

        logger.info(f"Initialized LlamaClient configured with OpenRouter Model: '{self.model_name}'")
        self.init_client()

    def init_client(self):
        """Validates OpenRouter API key and prepares headers."""
        if not self.api_key or self.api_key in ["", "YOUR_OPENROUTER_API_KEY"]:
            self.last_error_reason = "OPENROUTER_API_KEY missing or set to placeholder in .env"
            logger.warning(f"OpenRouter initialization: {self.last_error_reason}. Active local fallback engine.")
            self.client_enabled = False
        else:
            self.client_enabled = True
            logger.info(f"OpenRouter API Client initialized successfully. Active Key: {self.get_api_key_status()}")

    def get_api_key_status(self) -> str:
        """Returns masked OpenRouter API key status."""
        if not self.api_key or self.api_key in ["", "YOUR_OPENROUTER_API_KEY"]:
            return "Missing"
        k = self.api_key.strip()
        if len(k) > 12:
            return f"Loaded ({k[:7]}...{k[-4:]})"
        return "Loaded"

    def test_connection(self) -> Tuple[bool, str]:
        """
        Sends a probe query ('Hello') to OpenRouter API to verify connectivity.
        Returns: (is_connected: bool, status_message: str)
        """
        if not self.client_enabled:
            return False, f"API Key missing ({self.last_error_reason or 'No OPENROUTER_API_KEY in .env'})"

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "http://localhost:8501",
            "X-Title": "DataLens AI - Business Intelligence & Data Quality Platform"
        }
        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "user", "content": "Hello"}
            ],
            "max_tokens": 10,
            "temperature": 0.0
        }

        try:
            start_t = time.time()
            logger.info(f"Sending connection test probe to OpenRouter API ({self.api_url}, model={self.model_name})")
            resp = requests.post(self.api_url, headers=headers, json=payload, timeout=15.0)
            elapsed = round(time.time() - start_t, 3)

            if resp.status_code == 200:
                data = resp.json()
                choices = data.get("choices", [])
                if choices and len(choices) > 0:
                    msg = f"Connected ({self.model_name} | {elapsed}s)"
                    logger.info(f"OpenRouter test_connection SUCCESSFUL in {elapsed}s")
                    return True, msg
                else:
                    err_msg = "OpenRouter returned empty choices array."
                    self.last_error_reason = err_msg
                    return False, err_msg
            else:
                err_text = resp.text[:200]
                status_code = resp.status_code
                if status_code == 401:
                    err_msg = "Invalid API Key (401)"
                elif status_code == 403:
                    err_msg = "Permission Denied (403)"
                elif status_code == 404:
                    err_msg = f"Model Not Found (404: {self.model_name})"
                elif status_code == 429:
                    err_msg = f"Quota / Rate Limit Exceeded (429)"
                else:
                    err_msg = f"HTTP Error {status_code}: {err_text}"

                self.last_error_reason = err_msg
                logger.warning(f"OpenRouter probe failed: {err_msg}")
                return False, f"OpenRouter Connection Failed: {err_msg}"
        except requests.exceptions.Timeout:
            self.last_error_reason = "Network Timeout connecting to OpenRouter"
            logger.warning(self.last_error_reason)
            return False, f"OpenRouter Connection Failed: {self.last_error_reason}"
        except Exception as e:
            self.last_error_reason = f"Network Failure: {str(e)}"
            logger.error(self.last_error_reason)
            return False, f"OpenRouter Connection Failed: {self.last_error_reason}"

    def _call_openrouter(self, system_prompt: str, user_prompt: str, chat_history: Optional[List[Dict[str, str]]] = None) -> Optional[str]:
        """
        Executes HTTP POST request to OpenRouter chat completions endpoint.
        Logs timestamp, URL, model ID, prompt size, latency, token usage, and status code.
        """
        if not self.client_enabled:
            logger.warning("OpenRouter client disabled. Triggering fallback response.")
            return None

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "http://localhost:8501",
            "X-Title": "DataLens AI - Business Intelligence & Data Quality Platform"
        }

        messages = [{"role": "system", "content": system_prompt}]

        # Add validated multi-turn chat history if available
        if chat_history and isinstance(chat_history, list):
            for item in chat_history[-10:]:
                if isinstance(item, dict):
                    role = item.get("role", "user")
                    content = item.get("content", "")
                    if role in ["user", "assistant"] and content:
                        messages.append({"role": role, "content": content})

        messages.append({"role": "user", "content": user_prompt})

        payload = {
            "model": self.model_name,
            "messages": messages,
            "temperature": self.temperature
        }

        try:
            start_t = time.time()
            total_prompt_len = sum([len(m["content"]) for m in messages])
            logger.info(f"OpenRouter Request Sent | Endpoint: {self.api_url} | Model: '{self.model_name}' | Total Prompt Len: {total_prompt_len} chars.")

            response = requests.post(self.api_url, headers=headers, json=payload, timeout=self.timeout)
            latency = round(time.time() - start_t, 3)

            if response.status_code == 200:
                res_json = response.json()
                usage = res_json.get("usage", {})
                tokens_total = usage.get("total_tokens", "N/A")
                choices = res_json.get("choices", [])

                if choices and len(choices) > 0:
                    out_text = choices[0].get("message", {}).get("content", "").strip()
                    logger.info(f"OpenRouter Response Received | Model: '{self.model_name}' | HTTP Status: 200 OK | Response Time: {latency}s | Tokens Used: {tokens_total} | Out Len: {len(out_text)} chars.")
                    return out_text
                else:
                    logger.warning("OpenRouter API returned status 200 but choices array was empty.")
                    self.last_error_reason = "OpenRouter returned empty choices payload"
                    return None
            else:
                status_code = response.status_code
                err_text = response.text[:200]

                if status_code == 401:
                    self.last_error_reason = "Invalid API Key (HTTP 401)"
                elif status_code == 403:
                    self.last_error_reason = "Permission Denied (HTTP 403)"
                elif status_code == 404:
                    self.last_error_reason = f"Model Not Found: '{self.model_name}' (HTTP 404)"
                elif status_code == 429:
                    self.last_error_reason = "Rate Limit / Quota Exceeded (HTTP 429)"
                elif status_code >= 500:
                    self.last_error_reason = f"OpenRouter Server Error (HTTP {status_code})"
                else:
                    self.last_error_reason = f"HTTP Error {status_code}: {err_text}"

                logger.error(f"OpenRouter API Failure | Status: {status_code} | Reason: {self.last_error_reason}")
                return None

        except requests.exceptions.Timeout:
            self.last_error_reason = f"Request Timeout after {self.timeout}s"
            logger.error(f"OpenRouter Error: {self.last_error_reason}")
            return None
        except Exception as e:
            self.last_error_reason = f"Network Exception: {str(e)}"
            logger.exception(f"OpenRouter Exception: {e}")
            return None

    def answer_question(
        self,
        metrics: Dict[str, Any],
        cleaning_ops: List[str],
        question: str,
        chat_history: Optional[List[Any]] = None
    ) -> str:
        """
        Answers dataset-specific questions using OpenRouter REST API.
        Combines System Persona, Dataset Statistics, Cleaning History, and User Prompt.
        """
        try:
            if not isinstance(question, str) or not question.strip():
                return "Please provide a valid question."

            if not isinstance(metrics, dict):
                metrics = {}

            if not isinstance(cleaning_ops, list):
                cleaning_ops = []

            # Extract detailed statistics context
            rows = metrics.get("original_rows", 0)
            cols = metrics.get("columns", [])
            dtypes = metrics.get("dtypes", {})
            missing = metrics.get("missing_values", {})
            total_missing = sum(missing.values()) if isinstance(missing, dict) else 0
            dups = metrics.get("duplicate_count", 0)
            outliers = metrics.get("outliers", {})
            total_outliers = sum(outliers.values()) if isinstance(outliers, dict) else 0
            invalid_records = metrics.get("invalid_records", {})
            score_b = metrics.get("quality_score_before", 0)
            score_a = metrics.get("quality_score_after", score_b)

            stats_summary = (
                f"- Dataset Shape: {rows:,} rows, {len(cols)} columns\n"
                f"- Columns List: {cols}\n"
                f"- Data Types per Column: {dtypes}\n"
                f"- Missing Cells Total: {total_missing:,} -> Per Column: {missing}\n"
                f"- Duplicate Rows: {dups:,}\n"
                f"- Outlier Fields (IQR Bounds): {total_outliers:,} -> Per Column: {outliers}\n"
                f"- Invalid Semantic Records (emails/ages/dates): {invalid_records}\n"
                f"- Quality Score: Initial = {score_b}/100 | Current = {score_a}/100"
            )

            ops_summary = "\n".join([f"- {op}" for op in cleaning_ops]) if cleaning_ops else "No pandas cleaning operations applied yet."

            system_prompt = (
                "You are an expert Senior Data Analyst, Data Architect, and Business Intelligence Specialist. "
                "Provide accurate, practical, and dataset-aware responses in clear business language. "
                "Include actionable insights, quality assessments, Machine Learning readiness evaluations, and recommendations."
            )

            user_prompt = (
                f"### Dataset Diagnostic Context:\n"
                f"Dataset Profiling Metrics:\n{stats_summary}\n\n"
                f"Applied Preprocessing Log:\n{ops_summary}\n\n"
                f"### User Question:\n{question.strip()}\n\n"
                f"Analyze the dataset context above and answer the user question directly."
            )

            # Invoke OpenRouter REST API
            ai_text = self._call_openrouter(system_prompt, user_prompt, chat_history=chat_history)

            if ai_text:
                return ai_text

            # Error fallback message
            err_reason = self.last_error_reason or "API Connection unavailable"
            logger.warning(f"Answer Fallback active for question '{question}'. Reason: {err_reason}")

            return (
                f"### ⚠️ OpenRouter AI Service Notice\n\n"
                f"**Status/Reason**: {err_reason}\n\n"
                f"**Configured Model**: `{self.model_name}`\n\n"
                f"**Troubleshooting Checklist**:\n"
                f"1. Verify `OPENROUTER_API_KEY` in your `.env` file.\n"
                f"2. Check model credits and status at [OpenRouter Keys](https://openrouter.ai/keys).\n"
                f"3. Verify model choice: `OPENROUTER_MODEL=deepseek/deepseek-chat`.\n\n"
                f"--- \n"
                f"**Quick Metric Context**:\n"
                f"- Dataset Dimensions: **{rows:,} rows x {len(cols)} columns**\n"
                f"- Quality Score: **{score_a} / 100**\n"
                f"- Total Null Cells: **{total_missing:,}** | Duplicates: **{dups:,}**"
            )
        except Exception as e:
            logger.exception(f"Exception in answer_question: {e}")
            return f"⚠️ Connection processing error: {str(e)}"

    def generate_summary(self, metrics: Dict[str, Any]) -> str:
        """Generates Executive Data Quality Summary via OpenRouter API."""
        try:
            system_prompt = "You are a Senior Data Analyst. Write a high-level, executive summary of dataset profiling metrics and risks."
            user_prompt = f"Write an executive summary for dataset profile: {json.dumps(metrics, indent=2)}"

            out = self._call_openrouter(system_prompt, user_prompt)
            if out:
                return out

            err_reason = self.last_error_reason or "API Connection unavailable"
            return f"### Executive Summary\n\n*OpenRouter Briefing Unavailable ({err_reason}).*\n\nDataset contains **{metrics.get('original_rows', 0):,} rows** with baseline Quality Score of **{metrics.get('quality_score_before', 0)}/100**."
        except Exception as e:
            logger.exception(f"Error in generate_summary: {e}")
            return f"Executive summary unavailable: {str(e)}"

    def generate_recommendations(self, metrics: Dict[str, Any], cleaning_ops: List[str]) -> str:
        """Generates Business & Governance Recommendations via OpenRouter API."""
        try:
            system_prompt = "You are a Data Architect. Provide 3-5 practical data engineering and governance recommendations."
            user_prompt = f"Provide data architecture recommendations for dataset metrics: {json.dumps(metrics, indent=2)}\nApplied operations: {cleaning_ops}"

            out = self._call_openrouter(system_prompt, user_prompt)
            if out:
                return out

            err_reason = self.last_error_reason or "API Connection unavailable"
            return f"### Business Recommendations\n\n*OpenRouter Recommendations Unavailable ({err_reason}).*\n\n1. **Upstream Schema Enforcement**: Validate inputs at backend API bounds.\n2. **Unique Constraints**: Prevent duplicate rows."
        except Exception as e:
            logger.exception(f"Error in generate_recommendations: {e}")
            return f"Recommendations unavailable: {str(e)}"

    def executive_summary(self, metrics: Dict[str, Any], cleaning_ops: Optional[List[str]] = None) -> str:
        """Generates comprehensive executive report briefing."""
        summary = self.generate_summary(metrics)
        recommendations = self.generate_recommendations(metrics, cleaning_ops or [])
        return f"{summary}\n\n{recommendations}"

    def generate_business_insights(self, metrics: Dict[str, Any]) -> str:
        """Generates Business Domain Insights via OpenRouter API."""
        try:
            system_prompt = "You are a Business Intelligence Consultant. Generate strategic business domain insights from dataset profiling data."
            user_prompt = f"Provide 3 strategic business domain insights for dataset metrics: {json.dumps(metrics, indent=2)}"

            out = self._call_openrouter(system_prompt, user_prompt)
            if out:
                return out

            err_reason = self.last_error_reason or "API Connection unavailable"
            return f"### Business Insights\n\n*OpenRouter Business Insights Unavailable ({err_reason}).*"
        except Exception as e:
            logger.exception(f"Error in generate_business_insights: {e}")
            return f"Business insights unavailable: {str(e)}"

    def ml_readiness_analysis(self, metrics: Dict[str, Any]) -> str:
        """Assesses dataset readiness for Machine Learning pipelines via OpenRouter API."""
        try:
            score = metrics.get("quality_score_after") or metrics.get("quality_score_before", 0)
            system_prompt = "You are a Machine Learning Lead Engineer. Assess dataset readiness for feature engineering and model training."
            user_prompt = f"Assess Machine Learning pipeline readiness for dataset profiling metrics: {json.dumps(metrics, indent=2)}"

            out = self._call_openrouter(system_prompt, user_prompt)
            if out:
                return out

            err_reason = self.last_error_reason or "API Connection unavailable"
            readiness = "READY FOR ML PIPELINES" if score >= 80 else "NEEDS PREPROCESSING BEFORE ML"
            return f"### Machine Learning Readiness: **{readiness}**\n\n*OpenRouter ML Readiness Assessment Unavailable ({err_reason}).*\n- Current Quality Score: {score}/100"
        except Exception as e:
            logger.exception(f"Error in ml_readiness_analysis: {e}")
            return f"ML readiness assessment unavailable: {str(e)}"

    def cleaning_explanation(self, metrics: Dict[str, Any]) -> str:
        """Explains applied cleaning operations and data transformations."""
        try:
            system_prompt = "You are a Data Quality Specialist. Explain why data cleaning operations were applied to the dataset."
            user_prompt = f"Explain cleaning operations applied for dataset metrics: {json.dumps(metrics, indent=2)}"

            out = self._call_openrouter(system_prompt, user_prompt)
            if out:
                return out

            err_reason = self.last_error_reason or "API Connection unavailable"
            return f"### Cleaning Rationale\n\n*Explanation Unavailable ({err_reason}).*"
        except Exception as e:
            logger.exception(f"Error in cleaning_explanation: {e}")
            return f"Cleaning explanation unavailable: {str(e)}"
