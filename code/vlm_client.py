"""Step 5a: one Gemini VLM call with structured JSON output.

This module owns the API boundary: dotenv loading, request spacing, content
conversion, and response parsing. It does not build prompts and never reads a
claim record. No retries and no concurrency support yet.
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

from code.prompt_builder import RESPONSE_JSON_SCHEMA


# Monkeypatchable seam for the shipped code/.env location.
_MODULE_ENV_PATH = Path(__file__).resolve().parent / ".env"

# Module-level rate-limit state. This is intentionally NOT thread-safe; add a
# lock before introducing concurrent calls.
_last_call_time = None
_now = time.monotonic
_sleep = time.sleep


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


def call_vlm(prompt: dict) -> dict:
    """Send ``prompt`` to Gemini once and return the parsed JSON object."""
    _load_env()
    _wait_for_interval(_request_interval())

    client = genai.Client()
    model = os.getenv("GEMINI_MODEL") or "gemini-3.5-flash-lite"
    config = types.GenerateContentConfig(
        system_instruction=prompt["system_prompt"],
        response_mime_type="application/json",
        response_json_schema=RESPONSE_JSON_SCHEMA,
    )
    response = client.models.generate_content(
        model=model,
        contents=_to_parts(prompt["user_content"]),
        config=config,
    )

    parsed = getattr(response, "parsed", None)
    if parsed is not None:
        result = parsed.model_dump() if hasattr(parsed, "model_dump") else parsed
    else:
        text = getattr(response, "text", None)
        if not text:
            raise ValueError("Gemini returned an empty response.")
        try:
            result = json.loads(text)
        except (TypeError, ValueError):
            raise ValueError("Gemini returned invalid JSON.") from None

    if not isinstance(result, dict):
        raise ValueError("Gemini response JSON must be an object.")
    return result
