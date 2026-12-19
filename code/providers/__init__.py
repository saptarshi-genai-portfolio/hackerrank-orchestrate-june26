"""Shared exceptions and helpers for VLM provider adapters."""

from __future__ import annotations

import base64


class VLMEmptyResponse(ValueError):
    """The VLM provider returned no usable response payload."""


class VLMInvalidJSON(ValueError):
    """The VLM provider's text response could not be decoded as JSON."""


def parse_data_url(url: str) -> tuple[str, bytes]:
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


def resolve_response_schema(prompt: dict) -> dict:
    """Return the prompt's response schema, falling back to the default union schema."""
    response_schema = prompt.get("response_schema")
    if response_schema is None:
        from code.prompt_builder import RESPONSE_JSON_SCHEMA

        response_schema = RESPONSE_JSON_SCHEMA
    return response_schema
