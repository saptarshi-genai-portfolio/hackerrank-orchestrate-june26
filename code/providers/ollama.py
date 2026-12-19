"""Ollama provider adapter using plain HTTP (/api/chat) with structured output."""

from __future__ import annotations

import base64
import json
import math
import os
from urllib.parse import urlparse

import requests

from code.providers import (
    VLMEmptyResponse,
    VLMInvalidJSON,
    parse_data_url,
    resolve_response_schema,
)

DEFAULT_OLLAMA_HOST = "http://localhost:11434"
DEFAULT_OLLAMA_TIMEOUT = 120.0

_VISION_ERROR_MARKERS = (
    "does not support images",
    "image input",
    "vision",
    "multimodal",
    "missing image",
)
_FORMAT_ERROR_MARKERS = (
    "structured output",
    "json schema",
    "unsupported format",
    "invalid format",
    "format",
    "schema",
)


def _ollama_host() -> str:
    raw = (os.getenv("OLLAMA_HOST") or "").strip()
    host = (raw or DEFAULT_OLLAMA_HOST).rstrip("/")
    parsed = urlparse(host)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("OLLAMA_HOST must be a valid http:// or https:// URL.")
    return host


def _ollama_model() -> str:
    model = (os.getenv("OLLAMA_MODEL") or "").strip()
    if not model:
        raise ValueError("OLLAMA_MODEL is required when using the ollama provider.")
    return model


def _ollama_timeout() -> float:
    raw = (os.getenv("OLLAMA_TIMEOUT") or "").strip()
    if not raw:
        return DEFAULT_OLLAMA_TIMEOUT
    try:
        timeout = float(raw)
    except (TypeError, ValueError):
        raise ValueError("OLLAMA_TIMEOUT must be a positive number.") from None
    if math.isnan(timeout) or math.isinf(timeout) or timeout <= 0:
        raise ValueError("OLLAMA_TIMEOUT must be a positive number.")
    return timeout


def _ollama_num_ctx() -> int | None:
    raw = (os.getenv("OLLAMA_NUM_CTX") or "").strip()
    if not raw:
        return None
    try:
        value = int(raw)
    except (TypeError, ValueError):
        raise ValueError("OLLAMA_NUM_CTX must be a positive integer.") from None
    if value <= 0:
        raise ValueError("OLLAMA_NUM_CTX must be a positive integer.")
    return value


def _ollama_keep_alive() -> str | None:
    raw = (os.getenv("OLLAMA_KEEP_ALIVE") or "").strip()
    return raw or None


def _build_messages(system_prompt: str, user_content: list[dict]) -> list[dict]:
    """Map provider-neutral content blocks to Ollama chat messages.

    Preamble text blocks are grouped into the initial user message. Each image
    block is emitted in its own user message paired with its immediately
    preceding text label (e.g. ``Image [img_1]:``) and raw base64 bytes so the
    ID-to-image binding and ordering stay intact.
    """
    messages: list[dict] = [{"role": "system", "content": system_prompt}]
    pending_texts: list[str] = []

    for block in user_content:
        block_type = block.get("type")
        if block_type == "text":
            pending_texts.append(block["text"])
        elif block_type == "image_url":
            _, raw = parse_data_url(block["image_url"]["url"])
            encoded = base64.b64encode(raw).decode("ascii")
            label = ""
            if pending_texts:
                label = pending_texts.pop()
                if pending_texts:
                    messages.append(
                        {"role": "user", "content": "\n\n".join(pending_texts)}
                    )
                    pending_texts = []
            messages.append({"role": "user", "content": label, "images": [encoded]})
        else:
            raise ValueError(f"Unsupported prompt content type: {block_type!r}")

    if pending_texts:
        messages.append({"role": "user", "content": "\n\n".join(pending_texts)})
    return messages


def _error_hint(response) -> str:
    """Extract lowercase server error text strictly for internal classification."""
    try:
        payload = response.json()
        if isinstance(payload, dict) and isinstance(payload.get("error"), str):
            return payload["error"].lower()
    except (ValueError, TypeError, AttributeError):
        pass
    text = getattr(response, "text", None)
    return text.lower() if isinstance(text, str) else ""


def _raise_for_status(response) -> None:
    status = getattr(response, "status_code", 200)
    if status < 400:
        return
    if status in (401, 403):
        raise RuntimeError("Ollama authentication failed (check OLLAMA_API_KEY).")
    if status == 404:
        raise RuntimeError(
            "Ollama endpoint or model not found (check OLLAMA_HOST and OLLAMA_MODEL)."
        )
    if status == 400:
        hint = _error_hint(response)
        if any(marker in hint for marker in _VISION_ERROR_MARKERS):
            raise RuntimeError(
                "Configured OLLAMA_MODEL does not appear to support image input; "
                "select a vision-capable model."
            )
        if any(marker in hint for marker in _FORMAT_ERROR_MARKERS):
            raise RuntimeError(
                "Configured OLLAMA_MODEL or Ollama server does not support "
                "schema-constrained structured output."
            )
        raise RuntimeError("Ollama request failed with HTTP 400.")
    raise RuntimeError(f"Ollama request failed with HTTP {status}.")


def call(prompt: dict, *, max_output_tokens: int) -> tuple[dict, dict | None]:
    """Send ``prompt`` to Ollama ``/api/chat`` once and return ``(result_dict, usage)``."""
    model = _ollama_model()
    host = _ollama_host()
    timeout = _ollama_timeout()
    num_ctx = _ollama_num_ctx()
    keep_alive = _ollama_keep_alive()
    response_schema = resolve_response_schema(prompt)

    options: dict = {
        "temperature": 0,
        "num_predict": max_output_tokens,
    }
    if num_ctx is not None:
        options["num_ctx"] = num_ctx

    payload: dict = {
        "model": model,
        "messages": _build_messages(prompt["system_prompt"], prompt["user_content"]),
        "stream": False,
        "format": response_schema,
        "options": options,
    }
    if keep_alive is not None:
        payload["keep_alive"] = keep_alive

    headers: dict[str, str] = {"Content-Type": "application/json"}
    api_key = (os.getenv("OLLAMA_API_KEY") or "").strip()
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    url = f"{host}/api/chat"
    try:
        response = requests.post(url, json=payload, headers=headers, timeout=timeout)
    except requests.Timeout:
        raise TimeoutError(
            f"Ollama request timed out after {timeout}s for {host}."
        ) from None
    except requests.ConnectionError:
        raise ConnectionError(f"Could not connect to Ollama host {host}.") from None
    except requests.RequestException:
        raise RuntimeError(f"Ollama request failed for {host}.") from None

    _raise_for_status(response)

    try:
        data = response.json()
    except (TypeError, ValueError):
        raise VLMInvalidJSON("Ollama returned invalid JSON response envelope.") from None

    if not isinstance(data, dict):
        raise ValueError("Ollama response payload must be a JSON object.")

    prompt_tokens = data.get("prompt_eval_count")
    completion_tokens = data.get("eval_count")
    total_tokens = (
        prompt_tokens + completion_tokens
        if isinstance(prompt_tokens, int) and isinstance(completion_tokens, int)
        else None
    )
    usage = (
        {
            "prompt_token_count": prompt_tokens,
            "candidates_token_count": completion_tokens,
            "total_token_count": total_tokens,
        }
        if prompt_tokens is not None or completion_tokens is not None
        else None
    )

    message = data.get("message")
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str) or not content.strip():
        raise VLMEmptyResponse("Ollama returned an empty response.")

    try:
        result = json.loads(content)
    except (TypeError, ValueError):
        raise VLMInvalidJSON("Ollama returned invalid JSON.") from None

    if not isinstance(result, dict):
        raise ValueError("Ollama response JSON must be an object.")
    return result, usage
