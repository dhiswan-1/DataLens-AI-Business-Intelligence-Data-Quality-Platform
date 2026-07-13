import os
import yaml
import logging
from typing import Dict, List, Any, Optional
from dotenv import load_dotenv
import google.generativeai as genai

# Load environment variables from .env file
try:
    load_dotenv(override=True)
except Exception:
    pass

# Manual fallback parser for .env
if os.path.exists(".env"):
    try:
        with open(".env", "r", encoding="utf-8", errors="ignore") as _f:
            for _line in _f:
                _line = _line.strip()
                if _line and not _line.startswith("#") and "=" in _line:
                    _k, _v = _line.split("=", 1)
                    _k = _k.strip()
                    _v = _v.strip()
                    if _v.startswith(('"', "'")) and _v.endswith(('"', "'")):
                        _v = _v[1:-1]
                    os.environ[_k] = _v
    except Exception:
        pass

logger = logging.getLogger(__name__)

class LlamaClient:
    """Client for interacting with Google Gemini APIs with robust error handling and fallbacks."""

    def __init__(self, config_path: str = "config.yaml"):
        self.config_path = config_path
        self.model = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
        self.api_key = os.environ.get("GEMINI_API_KEY")
        self.temperature = 0.2
        self.timeout = 30.0
        
        self.load_config()
        self.init_gemini_client()

    def load_config(self):
        """Loads configuration from config.yaml for default temperatures/timeouts."""
        if os.path.exists(self.config_path):
            try:
                with open(self.config_path, "r") as f:
                    config = yaml.safe_load(f)
                    gemini_config = config.get("gemini", {})
                    self.temperature = float(gemini_config.get("temperature", self.temperature))
                    self.timeout = float(gemini_config.get("timeout", self.timeout))
            except Exception as e:
                logger.error(f"Failed to load config file: {e}. Using defaults.")

    def init_gemini_client(self):
        """Initializes the official Google GenerativeAI SDK if API key is present."""
        if not self.api_key or self.api_key == "YOUR_GEMINI_API_KEY":
            logger.warning("GEMINI_API_KEY is missing or set to placeholder. Falling back to local rules engine.")
            self.client_enabled = False
        else:
            try:
                genai.configure(api_key=self.api_key)
                self.client_enabled = True
                logger.info(f"Gemini API configured successfully using model: {self.model}")
            except Exception as e:
                logger.error(f"Error configuring Gemini SDK: {e}. Falling back to local rules engine.")
                self.client_enabled = False

    def _call_gemini(self, system_prompt: str, user_prompt: str) -> Optional[str]:
        """Helper function to run chat completions using Gemini API."""
        if not self.client_enabled:
            return None
        try:
            # Initialize model with system instruction
            model = genai.GenerativeModel(
                model_name=self.model,
                system_instruction=system_prompt
            )
            
            # Configure generation parameters
            generation_config = genai.types.GenerationConfig(
                temperature=self.temperature
            )
            
            # Request content generation
            response = model.generate_content(
                contents=user_prompt,
                generation_config=generation_config
            )
            return response.text.strip()
        except Exception as e:
            logger.warning(f"Gemini API connection or compilation error: {e}. Falling back to local engine.")
            return None

    def generate_summary(self, metrics: Dict[str, Any]) -> str:
        """Generates a professional executive summary of the data quality analysis."""
        system_prompt = "You are a professional Data Quality Analyst. Write a high-level, business-focused Executive Summary (1-2 paragraphs) summarizing the dataset's quality state."
        user_prompt = (
            f"Dataset quality overview:\n"
            f"- Original Rows: {metrics.get('original_rows', 0)}\n"
            f"- Cleaned Rows: {metrics.get('cleaned_rows', 0)}\n"
            f"- Data Quality Score Before: {metrics.get('quality_score_before', 0)}/100\n"
            f"- Data Quality Score After: {metrics.get('quality_score_after', 0)}/100\n"
            f"- Duplicates count: {metrics.get('duplicate_count', 0)}\n"
            f"Provide a summary explaining these metrics."
        )
        response = self._call_gemini(system_prompt, user_prompt)
        if response:
            return response
            
        # Fallback summary
        score_before = metrics.get('quality_score_before', 0)
        score_after = metrics.get('quality_score_after', 0)
        return (
            f"The dataset quality audit showed a starting score of **{score_before}/100**, indicating "
            f"notable data anomalies. Following the execution of automated Pandas cleaning rules, "
            f"the quality index successfully improved to **{score_after}/100** by addressing duplicates, "
            f"imputing null cells, capping outliers, and normalizing text and schema structures."
        )

    def explain_cleaning(self, metrics: Dict[str, Any], cleaning_ops: List[str]) -> str:
        """Explains the data cleaning operations performed and their business relevance."""
        system_prompt = "You are a Senior Data Engineer. Provide a brief explanation of the data cleaning steps completed and explain why they are critical for analytics and downstream models."
        ops_str = "\n".join([f"- {op}" for op in cleaning_ops]) if cleaning_ops else "None"
        user_prompt = (
            f"Cleaning operations applied:\n{ops_str}\n\n"
            f"Detail why clearing these issues improves decision-making, mitigates system bias, and prevents calculation errors."
        )
        response = self._call_gemini(system_prompt, user_prompt)
        if response:
            return response
            
        # Fallback cleaning explanation
        md = ["The following cleaning steps were executed to stabilize the dataset:"]
        if cleaning_ops:
            for op in cleaning_ops:
                md.append(f"- {op}: Restores column distribution stability and aligns formatting constraints.")
        else:
            md.append("- No cleaning actions were requested.")
        md.append("\nThese adjustments ensure downstream statistical evaluations (like correlations, regression models, and visualizations) are not skewed by malformed, duplicate, or blank values.")
        return "\n".join(md)

    def generate_recommendations(self, metrics: Dict[str, Any]) -> str:
        """Generates actionable recommendations for improving source data collection."""
        system_prompt = "You are an Enterprise Data Governance Architect. Outline 3 actionable recommendations to improve source data ingestion systems and prevent future anomalies."
        user_prompt = (
            f"Based on these detected issues, offer prevention advice:\n"
            f"- Missing fields: {self._format_dict_summary(metrics.get('missing_values', {}))}\n"
            f"- Outliers: {self._format_dict_summary(metrics.get('outliers', {}))}\n"
            f"- Schema failures: {self._format_dict_summary(metrics.get('invalid_records', {}))}"
        )
        response = self._call_gemini(system_prompt, user_prompt)
        if response:
            return response
            
        # Fallback recommendations
        return (
            "1. **Enforce Input Form Validation**: Apply frontend schema checks to eliminate invalid email layouts or out-of-range numerical fields (e.g. negative ages) at the point of entry.\n"
            "2. **Implement Mandatory database Constraints**: Set critical fields as NOT NULL in primary relational databases to prevent missing cells.\n"
            "3. **Prune Source Pipeline Duplications**: Configure unique primary keys or index limits on ingestion routes to automatically block duplicate transactional rows."
        )

    def answer_question(self, metrics: Dict[str, Any], cleaning_ops: List[str], question: str, chat_history: List[Dict[str, str]] = None) -> str:
        """Answers a user's interactive chat question about dataset quality."""
        system_prompt = "You are an expert Data Quality Advisor. Answer the user's question accurately based on the provided dataset context. Keep explanations concise, professional, and clear."
        
        chat_history_str = ""
        if chat_history:
            for msg in chat_history:
                role = "User" if msg.get("role") == "user" else "AI"
                chat_history_str += f"{role}: {msg.get('content')}\n"
                
        user_prompt = (
            f"Dataset Context:\n"
            f"- Rows (Orig/Cleaned): {metrics.get('original_rows')} / {metrics.get('cleaned_rows')}\n"
            f"- Quality Score: {metrics.get('quality_score_before')} -> {metrics.get('quality_score_after')}\n"
            f"- Actions completed: {', '.join(cleaning_ops) if cleaning_ops else 'None'}\n\n"
            f"Chat History:\n{chat_history_str}\n"
            f"User Question: {question}\n"
            f"Provide your answer in markdown:"
        )
        
        response = self._call_gemini(system_prompt, user_prompt)
        if response:
            return response
            
        # Fallback question responder
        return self._generate_fallback_qa(metrics, cleaning_ops, question)

    def generate_explanation(self, metrics: Dict[str, Any], cleaning_ops: List[str]) -> str:
        """Master function to compile the full narrative report (Summary + Cleaning Explanation + Recommendations + Review List)."""
        summary = self.generate_summary(metrics)
        explanation = self.explain_cleaning(metrics, cleaning_ops)
        recommendations = self.generate_recommendations(metrics)
        
        md = []
        md.append(f"# Data Quality & Cleaning Report")
        if not self.client_enabled:
            md.append(f"\n*Note: Gemini API Key was missing or invalid. Falling back to local rules engine.*")
            
        md.append(f"\n## 1. Executive Summary")
        md.append(summary)
        
        md.append(f"\n## 2. Business Explanation")
        md.append(explanation)
        
        md.append(f"\n## 3. Recommendations")
        md.append(recommendations)
        
        # Build review list
        md.append(f"\n## 4. Review List")
        manual_checks = []
        missing_values = metrics.get("missing_values", {})
        outliers = metrics.get("outliers", {})
        invalid_records = metrics.get("invalid_records", {})
        
        for col, count in missing_values.items():
            if count > 0:
                manual_checks.append(f"`{col}`: Had {count} missing fields that were imputed.")
        for col, count in outliers.items():
            if count > 0:
                manual_checks.append(f"`{col}`: Contained {count} outliers that were handled.")
        for col, counts in invalid_records.items():
            if isinstance(counts, dict):
                count = counts.get("total_invalid", 0)
            else:
                count = int(counts)
            if count > 0:
                manual_checks.append(f"`{col}`: Contained {count} schema-violating inputs.")
                
        if manual_checks:
            for check in manual_checks:
                md.append(f"- {check}")
        else:
            md.append(f"- No high-priority columns require manual review.")
            
        return "\n".join(md)

    def _format_dict_summary(self, d: Dict[str, Any]) -> str:
        """Formats details dictionary for text display in prompt."""
        if not d:
            return "None"
        items = []
        for k, v in d.items():
            if isinstance(v, dict):
                sub_items = ", ".join([f"{sk}={sv}" for sk, sv in v.items() if sv])
                items.append(f"{k} ({sub_items if sub_items else 'clean'})")
            else:
                items.append(f"{k} = {v}")
        return ", ".join(items)

    def _generate_fallback_qa(self, metrics: Dict[str, Any], cleaning_ops: List[str], question: str) -> str:
        """Returns standard responses to common questions if Gemini is offline."""
        q_lower = question.lower()
        if "missing" in q_lower or "null" in q_lower:
            missing_values = metrics.get("missing_values", {})
            total_missing = sum(missing_values.values()) if isinstance(missing_values, dict) else 0
            if total_missing == 0:
                return "The dataset had no missing values before cleaning."
            details = ", ".join([f"'{k}' ({v} nulls)" for k, v in missing_values.items() if v > 0])
            return f"The dataset contained {total_missing} missing values across columns: {details}. These were resolved based on your settings."
        elif "outlier" in q_lower or "skew" in q_lower:
            outliers = metrics.get("outliers", {})
            total_outliers = sum(outliers.values()) if isinstance(outliers, dict) else 0
            if total_outliers == 0:
                return "No outliers were detected in numerical columns."
            details = ", ".join([f"'{k}' ({v} outliers)" for k, v in outliers.items() if v > 0])
            return f"Outliers were detected in numerical columns: {details}. These were capped or dropped to prevent statistical bias."
        else:
            return (
                f"**Local Assistant Response:**\n\n"
                f"Your question: *\"{question}\"*\n\n"
                f"Dataset Context:\n"
                f"- Rows (Orig/Cleaned): {metrics.get('original_rows')} / {metrics.get('cleaned_rows')}\n"
                f"- Score (Before/After): {metrics.get('quality_score_before')} -> {metrics.get('quality_score_after')}\n"
                f"- Duplicates count: {metrics.get('duplicate_count')}\n\n"
                f"Please load a valid `GEMINI_API_KEY` in the `.env` file to enable dynamic Gemini custom chat completions."
            )
