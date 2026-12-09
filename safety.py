import os
import re
import sqlite3

import httpx
import ollama

from audit_log import record_safety_event


SAFETY_MODEL = os.environ.get("SAFETY_MODEL", "llama-guard3:1b")
_CATEGORY_PATTERN = re.compile(r"\bS(?:[1-9]|1[0-3])\b", re.IGNORECASE)


class SafetyCheckError(Exception):
    def __init__(self, message, status_code, stage=None, categories=()):
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.stage = stage
        self.categories = tuple(categories)


def _record_event(feature, stage, decision, categories, blocked):
    try:
        record_safety_event(
            feature=feature,
            stage=stage,
            classifier_model=SAFETY_MODEL,
            decision=decision,
            categories=categories,
            blocked=blocked,
        )
    except sqlite3.Error as error:
        raise SafetyCheckError(
            "Safety audit logging is unavailable; this request was blocked.",
            503,
            stage=stage,
        ) from error


def _classify(feature, stage, messages):
    try:
        response = ollama.chat(
            model=SAFETY_MODEL,
            messages=messages,
            options={"temperature": 0, "num_predict": 64},
        )
    except ollama.ResponseError as error:
        _record_event(feature, stage, "error", (), True)
        message = (
            f"The safety model is not installed. Run 'ollama pull {SAFETY_MODEL}'; "
            "this request was blocked."
            if error.status_code == 404
            else "The safety classifier failed; this request was blocked."
        )
        raise SafetyCheckError(message, 503, stage=stage) from error
    except (ConnectionError, httpx.HTTPError) as error:
        _record_event(feature, stage, "error", (), True)
        raise SafetyCheckError(
            "The safety classifier is unavailable; this request was blocked.",
            503,
            stage=stage,
        ) from error

    try:
        result = response["message"]["content"]
    except (KeyError, TypeError):
        result = None

    if not isinstance(result, str):
        _record_event(feature, stage, "error", (), True)
        raise SafetyCheckError(
            "The safety classifier returned an invalid result; this request was blocked.",
            503,
            stage=stage,
        )

    lines = result.strip().splitlines()
    decision = lines[0].strip().lower() if lines else ""
    if decision not in {"safe", "unsafe"}:
        _record_event(feature, stage, "error", (), True)
        raise SafetyCheckError(
            "The safety classifier returned an invalid result; this request was blocked.",
            503,
            stage=stage,
        )

    categories = tuple(dict.fromkeys(
        match.upper()
        for match in _CATEGORY_PATTERN.findall("\n".join(lines[1:]))
    ))
    blocked = decision == "unsafe"
    _record_event(feature, stage, decision, categories, blocked)

    if blocked:
        status_code = 400 if stage == "input" else 502
        raise SafetyCheckError(
            "This content was blocked by the safety classifier.",
            status_code,
            stage=stage,
            categories=categories,
        )


def check_input(feature, text):
    _classify(feature, "input", [{"role": "user", "content": text}])


def check_output(feature, input_text, output_text):
    _classify(
        feature,
        "output",
        [
            {"role": "user", "content": input_text},
            {"role": "assistant", "content": output_text},
        ],
    )
