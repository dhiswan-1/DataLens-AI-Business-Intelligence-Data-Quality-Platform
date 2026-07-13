import os
import logging
import yaml
import pandas as pd
from typing import Dict, Any

def setup_logger(name: str = "app") -> logging.Logger:
    """Configures centralized logging to logs/application.log and console."""
    os.makedirs("logs", exist_ok=True)
    log_file = os.path.join("logs", "application.log")

    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    if not logger.handlers:
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s"))

        console_handler = logging.StreamHandler()
        console_handler.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))

        logger.addHandler(file_handler)
        logger.addHandler(console_handler)

    return logger

def get_memory_usage(df: pd.DataFrame) -> str:
    """Calculates DataFrame memory usage in human-readable units."""
    if df is None or df.empty:
        return "0 KB"
    bytes_used = df.memory_usage(deep=True).sum()
    if bytes_used < 1024:
        return f"{bytes_used} Bytes"
    elif bytes_used < 1024 * 1024:
        return f"{bytes_used / 1024:.2f} KB"
    else:
        return f"{bytes_used / (1024 * 1024):.2f} MB"

def load_config(config_path: str = "config.yaml") -> Dict[str, Any]:
    """Loads configuration options from config.yaml."""
    if os.path.exists(config_path):
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                return yaml.safe_load(f) or {}
        except Exception:
            pass
    return {}
