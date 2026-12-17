"""Step 5a: one Gemini VLM call with structured JSON output.

This module owns the API boundary: dotenv loading, request spacing, content
conversion, generation config, token-usage capture, and response parsing. It
does not build prompts and never reads a claim record. SDK errors propagate so
a separate runner can add retries; there are no retries and no concurrency here.
"""

from __future__ import annotations

import base64
import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types


# Monkeypatchable seam for the shipped code/.env location.
_MODULE_ENV_PATH = Path(__file__).resolve().parent / ".env"

# Module-level rate-limit state. This is intentionally NOT thread-safe; add a
# lock before introducing concurrent calls.
_last_call_time = None
_now = time.monotonic
_sleep = time.sleep

# Token usage from the most recent call, for the evaluation report.
last_usage: dict | None = None

# Model families with a configurable thinking budget.
_THINKING_MODEL_MARKERS = ("gemini-2.5", "gemini-3")

_DEFAULT_MAX_OUTPUT_TOKENS = 2048


class VLMEmptyResponse(ValueError):
    """Gemini returned no usable response payload."""


class VLMInvalidJSON(ValueError):
    """Gemini's text response could not be decoded as JSON."""


def get_last_usage() -> dict | None:
    """Return a copy of the most recent token usage, or None if unavailable."""
    return dict(last_usage) if last_usage is not None else None


def _load_env() -> None:
    """Load project-root .env first, then the shipped code/.env as fallback.

    Both calls use override=False, so an already-set value wins. Loaded values
    are never printed or included in error messages.
    """
    load_dotenv()
    load_dotenv(_MODULE_ENV_PATH)


def _parse_data_url(url: str) -> tuple[str, bytes]:
    """Return ``(mime_type, raw_bytes)`` for a ``data:<mime>;base64,<b64>`` URL."""
    if not isinstance(url, str) or not url.startswith("data:"):
        raise ValueError("Image block must contain a data URL.")

    header, separator, payload = url.partition(",")
    if not separator or ";base64" not in header:
        raise ValueError("Malformed data URL in image block.")

    mime_type = header[len("data:") :].split(";", 1)[0] or "application/octet-stream"
    try:
        raw = base64.b64decode(payload, validate=True)
    except (ValueError, base64.binascii.Error):
        raise ValueError("Malformed base64 payload in image block.") from None
    return mime_type, raw


def _to_parts(user_content: list[dict]) -> list[types.Part]:
    """Convert prompt-builder content blocks to Gemini parts, preserving order."""
    parts = []
    for block in user_content:
        block_type = block.get("type")
        if block_type == "text":
            parts.append(types.Part.from_text(text=block["text"]))
        elif block_type == "image_url":
            mime_type, raw = _parse_data_url(block["image_url"]["url"])
            parts.append(types.Part.from_bytes(data=raw, mime_type=mime_type))
        else:
            raise ValueError(f"Unsupported prompt content type: {block_type!r}")
    return parts


def _request_interval() -> float:
    """Read LLM_REQUEST_INTERVAL at call time; default 6 seconds; 0 disables."""
    raw = os.getenv("LLM_REQUEST_INTERVAL", "6")
    try:
        interval = float(raw)
    except (TypeError, ValueError):
        return 6.0
    return max(0.0, interval)


def _wait_for_interval(interval: float) -> None:
    """Sleep only when consecutive calls are closer than ``interval`` seconds."""
    global _last_call_time

    if interval > 0 and _last_call_time is not None:
        elapsed = _now() - _last_call_time
        if elapsed < interval:
            _sleep(interval - elapsed)

    _last_call_time = _now()


def _max_output_tokens() -> int:
    """Read LLM_MAX_OUTPUT_TOKENS at call time; default 2048."""
    raw = os.getenv("LLM_MAX_OUTPUT_TOKENS", str(_DEFAULT_MAX_OUTPUT_TOKENS))
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return _DEFAULT_MAX_OUTPUT_TOKENS
    return value if value > 0 else _DEFAULT_MAX_OUTPUT_TOKENS


def _supports_thinking(model: str) -> bool:
    """Whether the selected model family exposes a thinking budget."""
    name = str(model).strip().lower()
    return any(marker in name for marker in _THINKING_MODEL_MARKERS)


def _thinking_config(model: str) -> types.ThinkingConfig | None:
    """Build a thinking config only when the model supports it and env is set."""
    raw = os.getenv("GEMINI_THINKING_BUDGET")
    if not raw or not _supports_thinking(model):
        return None
    try:
        budget = int(raw)
    except (TypeError, ValueError):
        return None
    if budget < 0:
        return None
    return types.ThinkingConfig(thinking_budget=budget)


def call_vlm(prompt: dict) -> dict:
    """Send ``prompt`` to Gemini once and return the parsed JSON object.

    Uses the schema carried by the prompt, falling back to the module default
    for older callers. Captures token usage in ``last_usage``; does not retry.
    """
    global last_usage
    last_usage = None

    _load_env()
    _wait_for_interval(_request_interval())

    response_schema = prompt.get("response_schema")
    if response_schema is None:
        # Lazy import keeps this module free of claim/prompt dependencies at
        # import time and preserves the default for existing callers.
        from code.prompt_builder import RESPONSE_JSON_SCHEMA

        response_schema = RESPONSE_JSON_SCHEMA

    client = genai.Client()
    model = os.getenv("GEMINI_MODEL") or "gemini-3.5-flash-lite"
    config_kwargs = {
        "system_instruction": prompt["system_prompt"],
        "response_mime_type": "application/json",
        "response_json_schema": response_schema,
        "temperature": 0,
        "candidate_count": 1,
        "max_output_tokens": _max_output_tokens(),
    }
    thinking_config = _thinking_config(model)
    if thinking_config is not None:
        config_kwargs["thinking_config"] = thinking_config
    config = types.GenerateContentConfig(**config_kwargs)

    response = client.models.generate_content(
        model=model,
        contents=_to_parts(prompt["user_content"]),
        config=config,
    )

    usage = getattr(response, "usage_metadata", None)
    if usage is not None:
        last_usage = {
            key: getattr(usage, key, None)
            for key in (
                "prompt_token_count",
                "candidates_token_count",
                "total_token_count",
            )
        }

    parsed = getattr(response, "parsed", None)
    if parsed is not None:
        result = parsed.model_dump() if hasattr(parsed, "model_dump") else parsed
    else:
        text = getattr(response, "text", None)
        if not text:
            raise VLMEmptyResponse("Gemini returned an empty response.")
        try:
            result = json.loads(text)
        except (TypeError, ValueError):
            raise VLMInvalidJSON("Gemini returned invalid JSON.") from None

    if not isinstance(result, dict):
        raise ValueError("Gemini response JSON must be an object.")
    return result
