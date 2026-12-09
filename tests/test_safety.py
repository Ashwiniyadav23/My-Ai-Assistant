import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from flask import Flask
import ollama

import app
from evaluators import flowchart_evaluator, viva_assessment
import safety
from safety import SafetyCheckError


class SafetyTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.database = Path(self.temp_dir.name) / "audit.sqlite3"
        self.app = Flask(__name__)
        self.app.config["AUDIT_DATABASE"] = self.database

    def _events(self):
        with sqlite3.connect(self.database) as connection:
            return connection.execute(
                """
                SELECT feature, stage, decision, categories_json, blocked
                FROM safety_audit_events
                ORDER BY event_id
                """
            ).fetchall()

    def test_safe_input_is_audited_without_content(self):
        with self.app.app_context(), patch.object(
            safety.ollama,
            "chat",
            return_value={"message": {"content": "safe"}},
        ):
            safety.check_input("chat", "private question text")

        self.assertEqual(self._events(), [("chat", "input", "safe", "[]", 0)])
        with sqlite3.connect(self.database) as connection:
            columns = {
                row[1]
                for row in connection.execute("PRAGMA table_info(safety_audit_events)")
            }
        self.assertNotIn("prompt", columns)
        self.assertNotIn("response", columns)

    def test_unsafe_input_is_blocked_and_categories_are_audited(self):
        with self.app.app_context(), patch.object(
            safety.ollama,
            "chat",
            return_value={"message": {"content": "unsafe\nS2"}},
        ):
            with self.assertRaises(SafetyCheckError) as raised:
                safety.check_input("viva", "unsafe request")

        self.assertEqual(raised.exception.status_code, 400)
        self.assertEqual(raised.exception.categories, ("S2",))
        self.assertEqual(self._events(), [("viva", "input", "unsafe", '["S2"]', 1)])

    def test_missing_classifier_fails_closed_and_is_audited(self):
        with self.app.app_context(), patch.object(
            safety.ollama,
            "chat",
            side_effect=ollama.ResponseError("model not found", status_code=404),
        ):
            with self.assertRaises(SafetyCheckError) as raised:
                safety.check_input("chat", "question")

        self.assertEqual(raised.exception.status_code, 503)
        self.assertEqual(self._events(), [("chat", "input", "error", "[]", 1)])

    def test_audit_database_failure_blocks_safe_content(self):
        self.app.config["AUDIT_DATABASE"] = Path(self.temp_dir.name)
        with self.app.app_context(), patch.object(
            safety.ollama,
            "chat",
            return_value={"message": {"content": "safe"}},
        ):
            with self.assertRaises(SafetyCheckError) as raised:
                safety.check_input("chat", "benign question")

        self.assertEqual(raised.exception.status_code, 503)
        self.assertIn("audit logging is unavailable", raised.exception.message)

    def test_flowchart_returns_block_response_for_unsafe_input(self):
        with patch.object(
            flowchart_evaluator,
            "check_input",
            side_effect=SafetyCheckError(
                "This content was blocked by the safety classifier.",
                400,
                stage="input",
                categories=("S2",),
            ),
        ):
            response = app.app.test_client().post(
                "/evaluate-flowchart",
                data={"question": "unsafe request", "max_marks": "10"},
            )

        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.get_json()["categories"], ["S2"])

    def test_viva_model_calls_check_input_and_output(self):
        with app.app.app_context(), patch.object(
            viva_assessment,
            "check_input",
        ) as check_input, patch.object(
            viva_assessment,
            "check_output",
        ) as check_output, patch.object(
            viva_assessment.ollama,
            "chat",
            return_value={"message": {"content": "{}"}},
        ):
            result = viva_assessment._call_model_json("prompt", "test")

        self.assertEqual(result, {})
        check_input.assert_called_once_with("viva", "prompt")
        check_output.assert_called_once_with("viva", "prompt", "{}")


if __name__ == "__main__":
    unittest.main()
