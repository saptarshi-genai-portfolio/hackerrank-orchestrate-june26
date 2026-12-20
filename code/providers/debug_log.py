"""Append-only structured debug logging for VLM calls under project-root logs/.

Secrets (API keys, Authorization headers, tokens) and raw image bytes/base64
payloads are always redacted before writing. Logging errors never break VLM
calls.
"""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from datetime import datetime
from pathlib import Path

# Monkeypatchable seam so tests can redirect logs to tmp_path.
LOGS_DIR = Path(__file__).resolve().parents[2] / "logs"
LOG_FILE_NAME = "vlm_calls.jsonl"

_SENSITIVE_HEADER_KEYS = frozenset(
    {"authorization", "x-api-key", "api-key", "cookie", "set-cookie", "proxy-authorization"}
)


def new_call_id() -> str:
    return uuid.uuid4().hex[:12]


def start_timer() -> float:
    return time.monotonic()


def elapsed_ms(started_at: float) -> float:
    return round((time.monotonic() - started_at) * 1000.0, 2)


def sanitize_headers(headers: dict | None) -> dict:
    if not headers:
        return {}
    cleaned = {}
    for key, value in headers.items():
        if str(key).strip().lower() in _SENSITIVE_HEADER_KEYS:
            cleaned[key] = "[REDACTED]"
        else:
            cleaned[key] = value
    return cleaned


def summarize_image_bytes(mime_type: str, raw: bytes, b64_len: int | None = None) -> dict:
    digest = hashlib.sha256(raw).hexdigest()[:12]
    info = {
        "__redacted_image__": True,
        "sent_in_payload": True,
        "mime_type": mime_type,
        "raw_bytes_len": len(raw),
        "sha256_12": digest,
    }
    if b64_len is not None:
        info["b64_len"] = b64_len
    return info


def summarize_schema(schema: dict | None) -> dict | None:
    if not isinstance(schema, dict):
        return None
    props = schema.get("properties")
    part_enum = None
    if isinstance(props, dict):
        obj_part = props.get("object_part")
        if isinstance(obj_part, dict):
            part_enum = obj_part.get("enum")
    canonical = json.dumps(schema, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return {
        "properties": list(props.keys()) if isinstance(props, dict) else [],
        "object_part_enum": part_enum,
        "sha256_12": hashlib.sha256(canonical).hexdigest()[:12],
    }


def _safe_json_default(obj):
    if isinstance(obj, (bytes, bytearray)):
        return f"<bytes len={len(obj)}>"
    if isinstance(obj, Path):
        return str(obj)
    return repr(obj)


def write_vlm_log(
    *,
    call_id: str,
    provider: str | None,
    model: str | None,
    status: str,
    duration_ms: float | None = None,
    request: dict | None = None,
    response: dict | None = None,
    error: dict | None = None,
) -> None:
    """Append one JSON line describing a VLM call to ``LOGS_DIR / LOG_FILE_NAME``."""
    entry = {
        "timestamp": datetime.now().astimezone().isoformat(),
        "call_id": call_id,
        "provider": provider,
        "model": model,
        "status": status,
        "duration_ms": duration_ms,
        "request": request,
        "response": response,
        "error": error,
    }
    try:
        log_dir = Path(LOGS_DIR)
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / LOG_FILE_NAME
        line = json.dumps(entry, ensure_ascii=False, default=_safe_json_default)
        with log_path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(line + "\n")
    except OSError:
        # Never let debug logging break the claim-review pipeline.
        pass
