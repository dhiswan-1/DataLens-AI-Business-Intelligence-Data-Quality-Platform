import sqlite3
import os
import json
from typing import Dict, List, Any, Optional
from utils.helpers import setup_logger

logger = setup_logger("database")
DB_PATH = "assistant_data.db"

def init_db():
    """Initializes SQLite database tables for file records, cleaning history, quality scores, and chat messages."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    # Files table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS files (
            file_id TEXT PRIMARY KEY,
            filename TEXT NOT NULL,
            file_path TEXT NOT NULL,
            cleaned_file_path TEXT,
            status TEXT NOT NULL,
            original_rows INTEGER,
            cleaned_rows INTEGER,
            columns_list TEXT,
            quality_score_before INTEGER,
            quality_score_after INTEGER,
            metrics TEXT,
            cleaning_ops TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    # Quality Scores History table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS quality_scores (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            file_id TEXT NOT NULL,
            score_before INTEGER,
            score_after INTEGER,
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (file_id) REFERENCES files (file_id)
        )
    """)

    # Chats table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS chats (
            chat_id TEXT PRIMARY KEY,
            file_id TEXT NOT NULL,
            messages TEXT NOT NULL,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (file_id) REFERENCES files (file_id)
        )
    """)

    conn.commit()
    conn.close()
    logger.info("Database initialized successfully.")

def save_file_record(
    file_id: str,
    filename: str,
    file_path: str,
    status: str = "uploaded",
    original_rows: Optional[int] = None,
    columns_list: Optional[List[str]] = None,
    metrics: Optional[Dict[str, Any]] = None
) -> None:
    """Saves or updates file metadata in SQLite DB."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cols_json = json.dumps(columns_list) if columns_list else None
    metrics_json = json.dumps(metrics) if metrics else None

    cursor.execute("""
        INSERT INTO files (file_id, filename, file_path, status, original_rows, columns_list, metrics)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(file_id) DO UPDATE SET
            filename=excluded.filename,
            file_path=excluded.file_path,
            status=excluded.status,
            original_rows=excluded.original_rows,
            columns_list=excluded.columns_list,
            metrics=excluded.metrics
    """, (file_id, filename, file_path, status, original_rows, cols_json, metrics_json))

    conn.commit()
    conn.close()

def update_cleaned_file_record(
    file_id: str,
    cleaned_file_path: str,
    cleaned_rows: int,
    quality_score_before: int,
    quality_score_after: int,
    metrics: Dict[str, Any],
    cleaning_ops: List[str]
) -> None:
    """Updates a file record with cleaning execution metrics and quality scores."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    metrics_json = json.dumps(metrics)
    ops_json = json.dumps(cleaning_ops)

    cursor.execute("""
        UPDATE files 
        SET cleaned_file_path = ?,
            cleaned_rows = ?,
            quality_score_before = ?,
            quality_score_after = ?,
            status = 'cleaned',
            metrics = ?,
            cleaning_ops = ?
        WHERE file_id = ?
    """, (cleaned_file_path, cleaned_rows, quality_score_before, quality_score_after, metrics_json, ops_json, file_id))

    cursor.execute("""
        INSERT INTO quality_scores (file_id, score_before, score_after)
        VALUES (?, ?, ?)
    """, (file_id, quality_score_before, quality_score_after))

    conn.commit()
    conn.close()

def get_file_record(file_id: str) -> Optional[Dict[str, Any]]:
    """Retrieves metadata for a given file ID."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    cursor.execute("SELECT * FROM files WHERE file_id = ?", (file_id,))
    row = cursor.fetchone()
    conn.close()

    if not row:
        return None

    res = dict(row)
    if res.get("columns_list"):
        res["columns_list"] = json.loads(res["columns_list"])
    if res.get("metrics"):
        res["metrics"] = json.loads(res["metrics"])
    if res.get("cleaning_ops"):
        res["cleaning_ops"] = json.loads(res["cleaning_ops"])

    return res

def save_chat_history(chat_id: str, file_id: str, messages: List[Dict[str, str]]) -> None:
    """Saves multi-turn chat history for a session."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    messages_json = json.dumps(messages)

    cursor.execute("""
        INSERT INTO chats (chat_id, file_id, messages, updated_at)
        VALUES (?, ?, ?, CURRENT_TIMESTAMP)
        ON CONFLICT(chat_id) DO UPDATE SET
            messages=excluded.messages,
            updated_at=CURRENT_TIMESTAMP
    """, (chat_id, file_id, messages_json))

    conn.commit()
    conn.close()

def get_chat_history(chat_id: str) -> List[Dict[str, str]]:
    """Fetches chat messages for a chat ID."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("SELECT messages FROM chats WHERE chat_id = ?", (chat_id,))
    row = cursor.fetchone()
    conn.close()

    if row:
        return json.loads(row[0])
    return []
