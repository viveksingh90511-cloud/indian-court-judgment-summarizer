import sqlite3
import json
import os
from typing import List, Dict, Any, Optional

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "judgments.db")

def get_connection():
    """Establishes and returns a connection to the SQLite database."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    """Initializes the database schema if it doesn't already exist."""
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS judgments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                case_title TEXT NOT NULL,
                judgment_text TEXT NOT NULL,
                summary TEXT NOT NULL,
                entities TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.commit()

def save_judgment(case_title: str, judgment_text: str, summary: str, entities: Dict[str, List[str]]) -> int:
    """Saves a judgment, its summary, and its extracted entities to the database."""
    entities_str = json.dumps(entities)
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO judgments (case_title, judgment_text, summary, entities) VALUES (?, ?, ?, ?)",
            (case_title, judgment_text, summary, entities_str)
        )
        conn.commit()
        return cursor.lastrowid

def get_all_judgments() -> List[Dict[str, Any]]:
    """Retrieves all summarized judgments from the database."""
    with get_connection() as conn:
        cursor = conn.execute("SELECT id, case_title, summary, entities, created_at FROM judgments ORDER BY created_at DESC")
        rows = cursor.fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["entities"] = json.loads(item["entities"])
            result.append(item)
        return result

def get_judgment_by_id(judgment_id: int) -> Optional[Dict[str, Any]]:
    """Retrieves a single judgment details by its ID."""
    with get_connection() as conn:
        cursor = conn.execute("SELECT * FROM judgments WHERE id = ?", (judgment_id,))
        row = cursor.fetchone()
        if row:
            item = dict(row)
            item["entities"] = json.loads(item["entities"])
            return item
        return None

def delete_judgment(judgment_id: int) -> bool:
    """Deletes a judgment from the database by its ID."""
    with get_connection() as conn:
        cursor = conn.execute("DELETE FROM judgments WHERE id = ?", (judgment_id,))
        conn.commit()
        return cursor.rowcount > 0

def search_judgments(query: str) -> List[Dict[str, Any]]:
    """
    Searches case titles, full texts, and entities for a query string.
    Returns matching cases with summaries.
    """
    with get_connection() as conn:
        search_pattern = f"%{query}%"
        cursor = conn.execute(
            """
            SELECT id, case_title, summary, entities, created_at 
            FROM judgments 
            WHERE case_title LIKE ? 
               OR judgment_text LIKE ? 
               OR entities LIKE ? 
            ORDER BY created_at DESC
            """,
            (search_pattern, search_pattern, search_pattern)
        )
        rows = cursor.fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["entities"] = json.loads(item["entities"])
            result.append(item)
        return result
