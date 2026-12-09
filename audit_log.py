import json
import sqlite3
import uuid
from contextlib import contextmanager
from pathlib import Path

from flask import current_app, g


@contextmanager
def _connection():
    database = Path(
        current_app.config.get(
            "AUDIT_DATABASE",
            Path(current_app.instance_path) / "safety_audit.sqlite3",
        )
    )
    database.parent.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(database, timeout=10)
    try:
        with connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS safety_audit_events (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    request_id TEXT NOT NULL,
                    feature TEXT NOT NULL,
                    stage TEXT NOT NULL CHECK (stage IN ('input', 'output')),
                    classifier_model TEXT NOT NULL,
                    decision TEXT NOT NULL CHECK (
                        decision IN ('safe', 'unsafe', 'error')
                    ),
                    categories_json TEXT NOT NULL,
                    blocked INTEGER NOT NULL CHECK (blocked IN (0, 1)),
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );

                CREATE INDEX IF NOT EXISTS safety_audit_request_idx
                    ON safety_audit_events(request_id, event_id);
                """
            )
            yield connection
    finally:
        connection.close()


def _assign_request_id():
    g.audit_request_id = uuid.uuid4().hex


def init_app(app):
    app.before_request(_assign_request_id)


def record_safety_event(feature, stage, classifier_model, decision, categories, blocked):
    request_id = getattr(g, "audit_request_id", None) or uuid.uuid4().hex
    with _connection() as connection:
        connection.execute(
            """
            INSERT INTO safety_audit_events
                (request_id, feature, stage, classifier_model, decision,
                 categories_json, blocked)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                request_id,
                feature,
                stage,
                classifier_model,
                decision,
                json.dumps(list(categories)),
                int(blocked),
            ),
        )
