import json
import sqlite3
import uuid
from contextlib import contextmanager
from pathlib import Path

from flask import current_app


@contextmanager
def _connection():
    database = Path(
        current_app.config.get(
            "VIVA_DATABASE",
            Path(current_app.instance_path) / "viva.sqlite3"
        )
    )
    database.parent.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(database, timeout=10)
    connection.row_factory = sqlite3.Row

    try:
        with connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS flowchart_contexts (
                    owner_id TEXT PRIMARY KEY,
                    question TEXT NOT NULL,
                    max_marks REAL NOT NULL,
                    evaluation_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS viva_sessions (
                    session_id TEXT PRIMARY KEY,
                    owner_id TEXT NOT NULL,
                    state_json TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );

                CREATE INDEX IF NOT EXISTS viva_sessions_owner_id
                    ON viva_sessions(owner_id);
                """
            )
            yield connection
    finally:
        connection.close()


def save_flowchart_context(owner_id, question, max_marks, evaluation):
    with _connection() as connection:
        connection.execute(
            """
            INSERT INTO flowchart_contexts
                (owner_id, question, max_marks, evaluation_json, updated_at)
            VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(owner_id) DO UPDATE SET
                question = excluded.question,
                max_marks = excluded.max_marks,
                evaluation_json = excluded.evaluation_json,
                updated_at = CURRENT_TIMESTAMP
            """,
            (
                owner_id,
                question,
                max_marks,
                json.dumps(evaluation),
            ),
        )


def get_flowchart_context(owner_id):
    with _connection() as connection:
        row = connection.execute(
            """
            SELECT question, max_marks, evaluation_json
            FROM flowchart_contexts
            WHERE owner_id = ?
            """,
            (owner_id,),
        ).fetchone()

    if row is None:
        return None

    return {
        "question": row["question"],
        "max_marks": row["max_marks"],
        "evaluation": json.loads(row["evaluation_json"]),
    }


def create_viva_session(owner_id, state):
    session_id = uuid.uuid4().hex

    with _connection() as connection:
        connection.execute(
            """
            INSERT INTO viva_sessions (session_id, owner_id, state_json)
            VALUES (?, ?, ?)
            """,
            (session_id, owner_id, json.dumps(state)),
        )

    return session_id


def get_viva_session(owner_id, session_id):
    with _connection() as connection:
        row = connection.execute(
            """
            SELECT state_json
            FROM viva_sessions
            WHERE owner_id = ? AND session_id = ?
            """,
            (owner_id, session_id),
        ).fetchone()

    if row is None:
        return None

    return json.loads(row["state_json"])


def update_viva_session(owner_id, session_id, state):
    with _connection() as connection:
        cursor = connection.execute(
            """
            UPDATE viva_sessions
            SET state_json = ?, updated_at = CURRENT_TIMESTAMP
            WHERE owner_id = ? AND session_id = ?
            """,
            (json.dumps(state), owner_id, session_id),
        )

    return cursor.rowcount == 1
