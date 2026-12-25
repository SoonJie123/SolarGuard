"""SQLite storage for inspection records."""

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

DEFAULT_DB_PATH: Path = Path(__file__).resolve().parent / "solarguard.db"


@contextmanager
def _connect(db_path: Path) -> Iterator[sqlite3.Connection]:
    """Open a connection, then commit or roll back and close."""
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path = DEFAULT_DB_PATH) -> None:
    """Create the table and indexes."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with _connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS inspections (
                inspection_id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                annotated_image_url TEXT NOT NULL,
                raw_severity_score REAL NOT NULL,
                normalized_severity_score REAL NOT NULL,
                priority_level TEXT NOT NULL,
                recommendation TEXT NOT NULL,
                class_breakdown_json TEXT NOT NULL,
                detections_json TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_inspections_priority_score
            ON inspections (priority_level, raw_severity_score DESC)
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_inspections_score
            ON inspections (raw_severity_score DESC)
            """
        )


def _row_to_record(row: sqlite3.Row) -> Dict[str, Any]:
    """Convert a row to a record."""
    return {
        "inspection_id": row["inspection_id"],
        "filename": row["filename"],
        "timestamp": row["timestamp"],
        "annotated_image_url": row["annotated_image_url"],
        "raw_severity_score": float(row["raw_severity_score"]),
        "normalized_severity_score": float(row["normalized_severity_score"]),
        "priority_level": row["priority_level"],
        "recommendation": row["recommendation"],
        "class_breakdown": json.loads(row["class_breakdown_json"]),
        "detections": json.loads(row["detections_json"]),
    }


def insert_inspection(record: Dict[str, Any], db_path: Path = DEFAULT_DB_PATH) -> None:
    """Save one record."""
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO inspections (
                inspection_id,
                filename,
                timestamp,
                annotated_image_url,
                raw_severity_score,
                normalized_severity_score,
                priority_level,
                recommendation,
                class_breakdown_json,
                detections_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record["inspection_id"],
                record["filename"],
                record["timestamp"],
                record["annotated_image_url"],
                float(record["raw_severity_score"]),
                float(record["normalized_severity_score"]),
                record["priority_level"],
                record["recommendation"],
                json.dumps(record.get("class_breakdown", [])),
                json.dumps(record.get("detections", [])),
            ),
        )


def fetch_priorities(
    priority_filter: Optional[str] = None,
    offset: int = 0,
    limit: Optional[int] = None,
    db_path: Path = DEFAULT_DB_PATH,
) -> Tuple[int, List[Dict[str, Any]]]:
    """Return (total, records), highest score first."""
    where_clause = ""
    params: List[Any] = []

    if priority_filter:
        where_clause = "WHERE priority_level = ?"
        params.append(priority_filter)

    with _connect(db_path) as conn:
        count_row = conn.execute(
            f"SELECT COUNT(*) AS total FROM inspections {where_clause}",
            params,
        ).fetchone()
        total_records = int(count_row["total"]) if count_row else 0

        query = (
            f"SELECT * FROM inspections {where_clause} "
            "ORDER BY raw_severity_score DESC, timestamp DESC"
        )
        query_params = list(params)

        if limit is not None:
            query += " LIMIT ? OFFSET ?"
            query_params.extend([int(limit), int(offset)])
        elif offset > 0:
            # OFFSET needs a LIMIT; -1 means no limit
            query += " LIMIT -1 OFFSET ?"
            query_params.append(int(offset))

        rows = conn.execute(query, query_params).fetchall()
        records = [_row_to_record(row) for row in rows]

    return total_records, records


def clear_inspections(db_path: Path = DEFAULT_DB_PATH) -> int:
    """Delete all records and return the count."""
    with _connect(db_path) as conn:
        cursor = conn.execute("DELETE FROM inspections")
        deleted_count = cursor.rowcount
    return int(deleted_count)