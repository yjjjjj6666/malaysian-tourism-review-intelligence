from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

try:
    from sqlalchemy import create_engine, text
    from sqlalchemy.engine import Connection as SQLAlchemyConnection
except ImportError:  # pragma: no cover - optional dependency for PostgreSQL deployment
    create_engine = None
    text = None
    SQLAlchemyConnection = Any  # type: ignore[assignment]


SQLITE_SCHEMA_STATEMENTS = [
    """
    CREATE TABLE IF NOT EXISTS raw_reviews (
        review_uid TEXT PRIMARY KEY,
        review_id INTEGER,
        source_review_id TEXT,
        text_hash TEXT,
        text TEXT,
        rating REAL,
        label TEXT,
        date TEXT,
        platform TEXT,
        source_file TEXT,
        location TEXT,
        item_name TEXT,
        country TEXT,
        lang_raw TEXT,
        lang_prob REAL,
        lang_group TEXT,
        lang_group_simple TEXT,
        final_lang TEXT,
        is_mixed INTEGER,
        owner_reply_text TEXT,
        owner_reply_date TEXT,
        inserted_at TEXT DEFAULT CURRENT_TIMESTAMP,
        updated_at TEXT DEFAULT CURRENT_TIMESTAMP
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS processed_reviews (
        review_uid TEXT PRIMARY KEY,
        review_id INTEGER,
        experiment_included INTEGER,
        dashboard_included INTEGER,
        experiment_window_start TEXT,
        experiment_window_end TEXT,
        date TEXT,
        platform TEXT,
        item_name TEXT,
        location TEXT,
        country TEXT,
        label TEXT,
        rating REAL,
        final_lang TEXT,
        broad_theme TEXT,
        topic INTEGER,
        topic_confidence REAL,
        updated_at TEXT DEFAULT CURRENT_TIMESTAMP
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS sentiment_predictions (
        review_uid TEXT PRIMARY KEY,
        sentiment_label TEXT,
        neg_prob REAL,
        neu_prob REAL,
        pos_prob REAL,
        prediction_source TEXT,
        predicted_at TEXT DEFAULT CURRENT_TIMESTAMP
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS theme_predictions (
        review_uid TEXT PRIMARY KEY,
        review_id INTEGER,
        broad_theme TEXT,
        topic INTEGER,
        topic_confidence REAL,
        manual_topic_name TEXT,
        topic_broad_theme TEXT,
        cleanliness_rule_strength REAL,
        scam_rule_strength REAL,
        support_rule_strength REAL,
        booking_rule_strength REAL,
        cleanliness_rule_hit INTEGER,
        predicted_at TEXT DEFAULT CURRENT_TIMESTAMP
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS complaint_state_predictions (
        review_uid TEXT PRIMARY KEY,
        review_id INTEGER,
        complaint_state TEXT,
        complaint_score REAL,
        unresolved_score REAL,
        escalation_score REAL,
        state_reason TEXT,
        owner_reply_present INTEGER,
        complaint_terms TEXT,
        unresolved_terms TEXT,
        escalation_terms TEXT,
        support_terms TEXT,
        evidence_terms TEXT,
        primary_emotion TEXT,
        secondary_emotion TEXT,
        emotion_confidence REAL,
        emotion_evidence_terms TEXT,
        predicted_at TEXT DEFAULT CURRENT_TIMESTAMP
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS governance_signals (
        review_uid TEXT PRIMARY KEY,
        review_id INTEGER,
        date TEXT,
        platform TEXT,
        item_name TEXT,
        location TEXT,
        broad_theme TEXT,
        complaint_state TEXT,
        primary_emotion TEXT,
        trend_status TEXT,
        stakeholder TEXT,
        priority_level TEXT,
        priority_score REAL,
        recommended_action TEXT,
        reasoning_snippet TEXT,
        generated_at TEXT DEFAULT CURRENT_TIMESTAMP
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS governance_theme_summary (
        broad_theme TEXT PRIMARY KEY,
        count INTEGER,
        complaint_count INTEGER,
        unresolved_count INTEGER,
        percentage REAL,
        avg_rating REAL,
        priority_level TEXT,
        priority_score REAL,
        recent_90d_count INTEGER,
        recent_90d_ratio REAL,
        recent_unresolved_count INTEGER,
        recent_unresolved_ratio REAL,
        trend_status TEXT,
        stakeholder TEXT,
        recommended_action TEXT,
        reasoning_snippet TEXT,
        generated_at TEXT DEFAULT CURRENT_TIMESTAMP
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS refresh_metadata (
        key TEXT PRIMARY KEY,
        value TEXT,
        updated_at TEXT DEFAULT CURRENT_TIMESTAMP
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS refresh_runs (
        run_id TEXT PRIMARY KEY,
        started_at TEXT,
        ended_at TEXT,
        status TEXT,
        triggered_by TEXT,
        step_plan TEXT,
        executed_steps TEXT,
        failed_step TEXT,
        duration_seconds REAL,
        details_path TEXT,
        created_at TEXT DEFAULT CURRENT_TIMESTAMP,
        updated_at TEXT DEFAULT CURRENT_TIMESTAMP
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS human_feedback (
        feedback_id TEXT PRIMARY KEY,
        review_uid TEXT,
        review_text TEXT,
        model_version TEXT,
        gate_prediction TEXT,
        complaint_probability REAL,
        predicted_labels TEXT,
        corrected_labels TEXT,
        topic_scores TEXT,
        user_decision TEXT,
        correction_reason TEXT,
        user_role TEXT,
        reviewer_name TEXT,
        created_at TEXT DEFAULT CURRENT_TIMESTAMP,
        updated_at TEXT DEFAULT CURRENT_TIMESTAMP
    )
    """,
]


def _postgresize(statement: str) -> str:
    return statement.replace("TEXT DEFAULT CURRENT_TIMESTAMP", "TIMESTAMP DEFAULT CURRENT_TIMESTAMP")


POSTGRES_SCHEMA_STATEMENTS = [_postgresize(statement) for statement in SQLITE_SCHEMA_STATEMENTS]


def _is_postgres_target(db_target: Path | str) -> bool:
    target_text = str(db_target).strip()
    return target_text.startswith(("postgresql://", "postgres://"))


def _sqlite_path_from_target(db_target: Path | str) -> Path:
    target_text = str(db_target).strip()
    if target_text.startswith("sqlite:///"):
        target_text = target_text.removeprefix("sqlite:///")
    return Path(target_text)


def _is_sqlalchemy_connection(conn: object) -> bool:
    return create_engine is not None and isinstance(conn, SQLAlchemyConnection)


def _sql_text(sql: str):
    return text(sql) if text is not None else sql


def _schema_statements_for_target(db_target: Path | str) -> list[str]:
    return POSTGRES_SCHEMA_STATEMENTS if _is_postgres_target(db_target) else SQLITE_SCHEMA_STATEMENTS


def database_backend(db_target: Path | str) -> str:
    return "postgresql" if _is_postgres_target(db_target) else "sqlite"


def database_exists(db_target: Path | str) -> bool:
    if _is_postgres_target(db_target):
        try:
            with connect(db_target):
                return True
        except Exception:
            return False
    return _sqlite_path_from_target(db_target).exists()


@contextmanager
def connect(db_target: Path | str):
    if _is_postgres_target(db_target):
        if create_engine is None:
            raise RuntimeError(
                "PostgreSQL support requires SQLAlchemy and psycopg. "
                "Install the updated requirements before using DATABASE_URL."
            )
        engine = create_engine(str(db_target), future=True)
        try:
            with engine.begin() as conn:
                yield conn
        finally:
            engine.dispose()
        return

    sqlite_path = _sqlite_path_from_target(db_target)
    sqlite_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(sqlite_path))
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def initialize_database(db_target: Path | str) -> None:
    if not _is_postgres_target(db_target):
        sqlite_path = _sqlite_path_from_target(db_target)
        sqlite_path.parent.mkdir(parents=True, exist_ok=True)
    with connect(db_target) as conn:
        for statement in _schema_statements_for_target(db_target):
            if _is_sqlalchemy_connection(conn):
                conn.execute(_sql_text(statement))
            else:
                conn.execute(statement)


def _normalize_value(value):
    if isinstance(value, pd.Timestamp):
        return value.isoformat() if not pd.isna(value) else None
    if hasattr(value, "item") and not isinstance(value, (str, bytes)):
        try:
            value = value.item()
        except Exception:
            pass
    if isinstance(value, (list, dict, set, tuple)):
        return str(value)
    if pd.isna(value):
        return None
    if isinstance(value, bool):
        return int(value)
    return value


def _records_for_sql(df: pd.DataFrame) -> list[dict[str, Any]]:
    records = df.copy()
    normalized: list[dict[str, Any]] = []
    for row in records.to_dict(orient="records"):
        normalized.append({key: _normalize_value(value) for key, value in row.items()})
    return normalized


def _execute_many(conn, sql: str, records: list[dict[str, Any]]) -> None:
    if not records:
        return
    if _is_sqlalchemy_connection(conn):
        conn.execute(_sql_text(sql), records)
    else:
        conn.executemany(sql, records)


def _execute_single(conn, sql: str, params: dict[str, Any] | None = None) -> None:
    if _is_sqlalchemy_connection(conn):
        conn.execute(_sql_text(sql), params or {})
    else:
        conn.execute(sql, params or {})


def read_sql_query(conn, query: str) -> pd.DataFrame:
    if _is_sqlalchemy_connection(conn):
        return pd.read_sql_query(_sql_text(query), conn)
    return pd.read_sql_query(query, conn)


def upsert_dataframe(
    conn,
    table_name: str,
    df: pd.DataFrame,
    key_columns: Iterable[str],
) -> None:
    if df.empty:
        return
    records = df.copy()
    columns = list(records.columns)
    placeholders = ", ".join([f":{column}" for column in columns])
    update_columns = [column for column in columns if column not in set(key_columns)]
    update_clause = ", ".join([f"{column}=excluded.{column}" for column in update_columns]) or ""
    sql = (
        f"INSERT INTO {table_name} ({', '.join(columns)}) VALUES ({placeholders}) "
        f"ON CONFLICT({', '.join(key_columns)}) DO UPDATE SET {update_clause}"
    )
    _execute_many(conn, sql, _records_for_sql(records))


def replace_dataframe(
    conn,
    table_name: str,
    df: pd.DataFrame,
) -> None:
    _execute_single(conn, f"DELETE FROM {table_name}")
    if df.empty:
        return
    records = df.copy()
    columns = list(records.columns)
    placeholders = ", ".join([f":{column}" for column in columns])
    sql = f"INSERT INTO {table_name} ({', '.join(columns)}) VALUES ({placeholders})"
    _execute_many(conn, sql, _records_for_sql(records))


def delete_missing_keys(
    conn,
    table_name: str,
    key_column: str,
    keep_keys: Iterable[object],
) -> None:
    keep_keys = [key for key in keep_keys if key is not None]
    if not keep_keys:
        _execute_single(conn, f"DELETE FROM {table_name}")
        return

    params = {f"key_{index}": key for index, key in enumerate(keep_keys)}
    placeholders = ", ".join([f":{name}" for name in params])
    _execute_single(
        conn,
        f"DELETE FROM {table_name} WHERE {key_column} NOT IN ({placeholders})",
        params,
    )


def set_metadata(conn, key: str, value: str) -> None:
    _execute_single(
        conn,
        """
        INSERT INTO refresh_metadata (key, value, updated_at)
        VALUES (:key, :value, CURRENT_TIMESTAMP)
        ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=CURRENT_TIMESTAMP
        """,
        {"key": key, "value": value},
    )


def record_refresh_run(
    conn,
    *,
    run_id: str,
    started_at: str,
    ended_at: str,
    status: str,
    triggered_by: str,
    step_plan: str,
    executed_steps: str,
    failed_step: str,
    duration_seconds: float,
    details_path: str,
) -> None:
    _execute_single(
        conn,
        """
        INSERT INTO refresh_runs (
            run_id,
            started_at,
            ended_at,
            status,
            triggered_by,
            step_plan,
            executed_steps,
            failed_step,
            duration_seconds,
            details_path,
            created_at,
            updated_at
        )
        VALUES (
            :run_id,
            :started_at,
            :ended_at,
            :status,
            :triggered_by,
            :step_plan,
            :executed_steps,
            :failed_step,
            :duration_seconds,
            :details_path,
            CURRENT_TIMESTAMP,
            CURRENT_TIMESTAMP
        )
        ON CONFLICT(run_id) DO UPDATE SET
            ended_at=excluded.ended_at,
            status=excluded.status,
            triggered_by=excluded.triggered_by,
            step_plan=excluded.step_plan,
            executed_steps=excluded.executed_steps,
            failed_step=excluded.failed_step,
            duration_seconds=excluded.duration_seconds,
            details_path=excluded.details_path,
            updated_at=CURRENT_TIMESTAMP
        """,
        {
            "run_id": run_id,
            "started_at": started_at,
            "ended_at": ended_at,
            "status": status,
            "triggered_by": triggered_by,
            "step_plan": step_plan,
            "executed_steps": executed_steps,
            "failed_step": failed_step,
            "duration_seconds": duration_seconds,
            "details_path": details_path,
        },
    )


def load_table(db_target: Path | str, table_name: str) -> pd.DataFrame:
    with connect(db_target) as conn:
        return read_sql_query(conn, f"SELECT * FROM {table_name}")


def query_table(db_target: Path | str, query: str) -> pd.DataFrame:
    with connect(db_target) as conn:
        return read_sql_query(conn, query)


def ensure_human_feedback_table(db_target: Path | str) -> None:
    statement = SQLITE_SCHEMA_STATEMENTS[-1]
    if _is_postgres_target(db_target):
        statement = POSTGRES_SCHEMA_STATEMENTS[-1]
    with connect(db_target) as conn:
        if _is_sqlalchemy_connection(conn):
            conn.execute(_sql_text(statement))
        else:
            conn.execute(statement)


def insert_human_feedback(db_target: Path | str, record: dict[str, Any]) -> None:
    ensure_human_feedback_table(db_target)
    fields = [
        "feedback_id",
        "review_uid",
        "review_text",
        "model_version",
        "gate_prediction",
        "complaint_probability",
        "predicted_labels",
        "corrected_labels",
        "topic_scores",
        "user_decision",
        "correction_reason",
        "user_role",
        "reviewer_name",
    ]
    payload = {field: _normalize_value(record.get(field)) for field in fields}
    with connect(db_target) as conn:
        _execute_single(
            conn,
            """
            INSERT INTO human_feedback (
                feedback_id,
                review_uid,
                review_text,
                model_version,
                gate_prediction,
                complaint_probability,
                predicted_labels,
                corrected_labels,
                topic_scores,
                user_decision,
                correction_reason,
                user_role,
                reviewer_name,
                created_at,
                updated_at
            )
            VALUES (
                :feedback_id,
                :review_uid,
                :review_text,
                :model_version,
                :gate_prediction,
                :complaint_probability,
                :predicted_labels,
                :corrected_labels,
                :topic_scores,
                :user_decision,
                :correction_reason,
                :user_role,
                :reviewer_name,
                CURRENT_TIMESTAMP,
                CURRENT_TIMESTAMP
            )
            ON CONFLICT(feedback_id) DO UPDATE SET
                review_uid=excluded.review_uid,
                review_text=excluded.review_text,
                model_version=excluded.model_version,
                gate_prediction=excluded.gate_prediction,
                complaint_probability=excluded.complaint_probability,
                predicted_labels=excluded.predicted_labels,
                corrected_labels=excluded.corrected_labels,
                topic_scores=excluded.topic_scores,
                user_decision=excluded.user_decision,
                correction_reason=excluded.correction_reason,
                user_role=excluded.user_role,
                reviewer_name=excluded.reviewer_name,
                updated_at=CURRENT_TIMESTAMP
            """,
            payload,
        )


def fetch_recent_human_feedback(db_target: Path | str, limit: int = 20) -> pd.DataFrame:
    ensure_human_feedback_table(db_target)
    safe_limit = max(1, min(int(limit), 200))
    with connect(db_target) as conn:
        return read_sql_query(
            conn,
            f"""
            SELECT
                created_at,
                user_decision,
                user_role,
                gate_prediction,
                predicted_labels,
                corrected_labels,
                correction_reason,
                review_text
            FROM human_feedback
            ORDER BY created_at DESC
            LIMIT {safe_limit}
            """,
        )
