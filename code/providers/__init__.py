"""Shared exceptions and helpers for VLM provider adapters."""

from __future__ import annotations

import base64
import io

from PIL import Image, UnidentifiedImageError

_FORMAT_MIME_TYPES = {
    "JPEG": "image/jpeg",
    "PNG": "image/png",
    "WEBP": "image/webp",
}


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


def normalize_image(
    mime_type: str, raw: bytes, max_dim: int
) -> tuple[str, bytes, dict]:
    """Fix MIME type from image bytes and convert RGBA/oversized images to RGB JPEG.

    When ``max_dim <= 0``, resizing is disabled and bytes pass through unchanged.
    Non-image payloads (e.g. unit-test stubs) also pass through unchanged.
    """
    if max_dim <= 0:
        return mime_type, raw, {"resized": False}

    try:
        with Image.open(io.BytesIO(raw)) as image:
            orig_size = image.size
            orig_mode = image.mode
            orig_format = image.format
            detected_mime = _FORMAT_MIME_TYPES.get(orig_format, mime_type)
            needs_resize = max(orig_size) > max_dim
            needs_convert = orig_mode != "RGB"
            if not needs_resize and not needs_convert and orig_format in _FORMAT_MIME_TYPES:
                return (
                    detected_mime,
                    raw,
                    {
                        "resized": False,
                        "orig_size": list(orig_size),
                        "orig_mode": orig_mode,
                        "orig_format": orig_format,
                    },
                )

            if orig_mode in ("RGBA", "LA") or (
                orig_mode == "P" and "transparency" in image.info
            ):
                rgba = image.convert("RGBA")
                background = Image.new("RGB", rgba.size, (255, 255, 255))
                background.paste(rgba, mask=rgba.split()[-1])
                working = background
            elif orig_mode != "RGB":
                working = image.convert("RGB")
            else:
                working = image.copy()

            if needs_resize:
                working.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)

            buffer = io.BytesIO()
            working.save(buffer, format="JPEG", quality=90, optimize=True)
            out_bytes = buffer.getvalue()
            return (
                "image/jpeg",
                out_bytes,
                {
                    "resized": needs_resize,
                    "converted_rgb": needs_convert,
                    "orig_size": list(orig_size),
                    "sent_size": list(working.size),
                    "orig_mode": orig_mode,
                    "orig_format": orig_format,
                },
            )
    except (UnidentifiedImageError, OSError):
        return mime_type, raw, {"resized": False}


def resolve_response_schema(prompt: dict) -> dict:
    """Return the prompt's response schema, falling back to the default union schema."""
    response_schema = prompt.get("response_schema")
    if response_schema is None:
        from code.prompt_builder import RESPONSE_JSON_SCHEMA

        response_schema = RESPONSE_JSON_SCHEMA
    return response_schema
