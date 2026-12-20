"""Ollama provider adapter using plain HTTP (/api/chat) with structured output."""

from __future__ import annotations

import base64
from copy import deepcopy
import io
import json
import math
import os
from urllib.parse import urlparse

import requests
from PIL import Image, UnidentifiedImageError

from code.providers import (
    VLMEmptyResponse,
    VLMInvalidJSON,
    parse_data_url,
    resolve_response_schema,
)
from code.providers.debug_log import (
    elapsed_ms,
    new_call_id,
    sanitize_headers,
    start_timer,
    summarize_image_bytes,
    summarize_schema,
    write_vlm_log,
)

DEFAULT_OLLAMA_HOST = "http://localhost:11434"
DEFAULT_OLLAMA_TIMEOUT = 120.0
DEFAULT_OLLAMA_MAX_IMAGE_DIM = 1024
DEFAULT_OLLAMA_REPEAT_PENALTY = 1.05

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


def _ollama_repeat_penalty() -> float:
    """Read OLLAMA_REPEAT_PENALTY; default 1.05 to curb loops without distorting booleans/IDs."""
    raw = (os.getenv("OLLAMA_REPEAT_PENALTY") or "").strip()
    if not raw:
        return DEFAULT_OLLAMA_REPEAT_PENALTY
    try:
        value = float(raw)
    except (TypeError, ValueError):
        raise ValueError("OLLAMA_REPEAT_PENALTY must be a positive number.") from None
    if math.isnan(value) or math.isinf(value) or value <= 0:
        raise ValueError("OLLAMA_REPEAT_PENALTY must be a positive number.")
    return value


def _bound_enum_arrays_for_ollama(schema: dict) -> dict:
    """Copy schema and cap enum arrays with maxItems to prevent grammar loops."""
    bounded = deepcopy(schema)
    props = bounded.get("properties")
    if not isinstance(props, dict):
        return bounded

    risk_flags = props.get("risk_flags")
    if isinstance(risk_flags, dict):
        enum_vals = (risk_flags.get("items") or {}).get("enum")
        if isinstance(enum_vals, list) and enum_vals:
            risk_flags["maxItems"] = len(enum_vals)
            risk_flags["uniqueItems"] = True

    obs_items = (props.get("per_image_observations") or {}).get("items")
    obs_props = obs_items.get("properties") if isinstance(obs_items, dict) else None
    quality = obs_props.get("quality_issues") if isinstance(obs_props, dict) else None
    if isinstance(quality, dict):
        enum_vals = (quality.get("items") or {}).get("enum")
        if isinstance(enum_vals, list) and enum_vals:
            quality["maxItems"] = len(enum_vals)
            quality["uniqueItems"] = True

    return bounded


def _ollama_max_image_dim() -> int:
    """Read OLLAMA_MAX_IMAGE_DIM; default 1024; 0 disables resizing."""
    raw = (os.getenv("OLLAMA_MAX_IMAGE_DIM") or "").strip()
    if not raw:
        return DEFAULT_OLLAMA_MAX_IMAGE_DIM
    try:
        value = int(raw)
    except (TypeError, ValueError):
        raise ValueError("OLLAMA_MAX_IMAGE_DIM must be a non-negative integer.") from None
    if value < 0:
        raise ValueError("OLLAMA_MAX_IMAGE_DIM must be a non-negative integer.")
    return value


def _normalize_image_for_ollama(
    mime_type: str, raw: bytes, max_dim: int
) -> tuple[str, bytes, dict]:
    """Convert RGBA/oversized images to RGB JPEG within ``max_dim``.

    Non-image payloads (e.g. unit-test stubs) pass through unchanged.
    """
    if max_dim <= 0:
        return mime_type, raw, {"resized": False}

    try:
        with Image.open(io.BytesIO(raw)) as image:
            orig_size = image.size
            orig_mode = image.mode
            orig_format = image.format
            needs_resize = max(orig_size) > max_dim
            needs_convert = orig_mode != "RGB"
            if not needs_resize and not needs_convert and orig_format in ("JPEG", "PNG", "WEBP"):
                return (
                    mime_type,
                    raw,
                    {"resized": False, "orig_size": list(orig_size), "orig_mode": orig_mode},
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


def _build_messages(
    system_prompt: str, user_content: list[dict], *, max_image_dim: int = 0
) -> tuple[list[dict], list[dict]]:
    """Map provider-neutral content blocks to Ollama chat messages.

    Returns ``(messages, log_messages)`` where ``log_messages`` replaces raw
    base64 image payloads with size/hash metadata.
    """
    messages: list[dict] = [{"role": "system", "content": system_prompt}]
    log_messages: list[dict] = [{"role": "system", "content": system_prompt}]
    pending_texts: list[str] = []

    for block in user_content:
        block_type = block.get("type")
        if block_type == "text":
            pending_texts.append(block["text"])
        elif block_type == "image_url":
            mime_type, raw = parse_data_url(block["image_url"]["url"])
            sent_mime, sent_raw, img_meta = _normalize_image_for_ollama(
                mime_type, raw, max_image_dim
            )
            encoded = base64.b64encode(sent_raw).decode("ascii")
            label = ""
            if pending_texts:
                label = pending_texts.pop()
                if pending_texts:
                    joined = "\n\n".join(pending_texts)
                    messages.append({"role": "user", "content": joined})
                    log_messages.append({"role": "user", "content": joined})
                    pending_texts = []
            messages.append({"role": "user", "content": label, "images": [encoded]})
            log_entry = summarize_image_bytes(sent_mime, sent_raw, b64_len=len(encoded))
            log_entry.update(img_meta)
            log_messages.append(
                {
                    "role": "user",
                    "content": label,
                    "images": [log_entry],
                }
            )
        else:
            raise ValueError(f"Unsupported prompt content type: {block_type!r}")

    if pending_texts:
        joined = "\n\n".join(pending_texts)
        messages.append({"role": "user", "content": joined})
        log_messages.append({"role": "user", "content": joined})
    return messages, log_messages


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


def _safe_response_text(response, limit: int = 4000) -> str | None:
    text = getattr(response, "text", None)
    if not isinstance(text, str):
        return None
    return text[:limit] if len(text) > limit else text


def _metadata_summary(data: dict) -> dict:
    message = data.get("message")
    return {
        "done": data.get("done"),
        "done_reason": data.get("done_reason"),
        "prompt_eval_count": data.get("prompt_eval_count"),
        "prompt_eval_cached_count": data.get("prompt_eval_cached_count"),
        "eval_count": data.get("eval_count"),
        "total_duration": data.get("total_duration"),
        "load_duration": data.get("load_duration"),
        "prompt_eval_duration": data.get("prompt_eval_duration"),
        "eval_duration": data.get("eval_duration"),
        "message_keys": list(message.keys()) if isinstance(message, dict) else None,
        "error": data.get("error"),
    }


def _empty_response_message(meta: dict, max_output_tokens: int, num_ctx: int | None) -> str:
    prefix = (
        "Ollama aborted generation prematurely"
        if meta.get("done") is False
        else "Ollama returned an empty response"
    )
    return (
        f"{prefix} "
        f"(done={meta.get('done')!r}, done_reason={meta.get('done_reason')!r}, "
        f"prompt_eval_count={meta.get('prompt_eval_count')!r}, "
        f"prompt_eval_cached_count={meta.get('prompt_eval_cached_count')!r}, "
        f"eval_count={meta.get('eval_count')!r}, "
        f"num_predict={max_output_tokens}, num_ctx={num_ctx!r}, "
        f"message_keys={meta.get('message_keys')!r})."
    )


def _invalid_json_message(
    exc: Exception,
    content: str,
    meta: dict,
    max_output_tokens: int,
    num_ctx: int | None,
) -> str:
    fenced = content.lstrip().startswith("```")
    detail = ""
    if isinstance(exc, json.JSONDecodeError):
        detail = f", error={exc.msg!r} at line {exc.lineno} col {exc.colno}"
    return (
        "Ollama returned invalid JSON "
        f"(done_reason={meta.get('done_reason')!r}, "
        f"prompt_eval_count={meta.get('prompt_eval_count')!r}, "
        f"eval_count={meta.get('eval_count')!r}, "
        f"num_predict={max_output_tokens}, num_ctx={num_ctx!r}, "
        f"content_len={len(content)}, fenced={fenced}{detail})."
    )


def call(
    prompt: dict, *, max_output_tokens: int, call_id: str | None = None
) -> tuple[dict, dict | None]:
    """Send ``prompt`` to Ollama ``/api/chat`` once and return ``(result_dict, usage)``."""
    cid = call_id or new_call_id()
    started = start_timer()
    model = None
    request_log: dict = {"max_output_tokens": max_output_tokens}
    response_log: dict | None = None

    try:
        model = _ollama_model()
        host = _ollama_host()
        timeout = _ollama_timeout()
        num_ctx = _ollama_num_ctx()
        keep_alive = _ollama_keep_alive()
        max_image_dim = _ollama_max_image_dim()
        repeat_penalty = _ollama_repeat_penalty()
        response_schema = _bound_enum_arrays_for_ollama(resolve_response_schema(prompt))

        options: dict = {
            "temperature": 0,
            "num_predict": max_output_tokens,
            "repeat_penalty": repeat_penalty,
        }
        if num_ctx is not None:
            options["num_ctx"] = num_ctx

        messages, log_messages = _build_messages(
            prompt["system_prompt"],
            prompt["user_content"],
            max_image_dim=max_image_dim,
        )
        payload: dict = {
            "model": model,
            "messages": messages,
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
        request_log = {
            "url": url,
            "host": host,
            "timeout": timeout,
            "stream": False,
            "options": options,
            "keep_alive": keep_alive,
            "max_image_dim": max_image_dim,
            "headers": sanitize_headers(headers),
            "messages": log_messages,
            "response_schema": summarize_schema(response_schema),
        }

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

        status_code = getattr(response, "status_code", 200)
        response_log = {"http_status": status_code}

        if status_code >= 400:
            response_log["raw_body"] = _safe_response_text(response)
            _raise_for_status(response)

        try:
            data = response.json()
        except (TypeError, ValueError):
            response_log["raw_body"] = _safe_response_text(response)
            raise VLMInvalidJSON("Ollama returned invalid JSON response envelope.") from None

        if not isinstance(data, dict):
            response_log["raw_payload_type"] = type(data).__name__
            raise ValueError("Ollama response payload must be a JSON object.")

        meta = _metadata_summary(data)
        response_log.update(meta)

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
        response_log["usage"] = usage

        message = data.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        response_log["raw_content"] = content

        if data.get("done") is False:
            raise VLMEmptyResponse(
                _empty_response_message(meta, max_output_tokens, num_ctx)
            )

        if not isinstance(content, str) or not content.strip():
            raise VLMEmptyResponse(_empty_response_message(meta, max_output_tokens, num_ctx))

        try:
            result = json.loads(content)
        except (TypeError, ValueError) as exc:
            raise VLMInvalidJSON(
                _invalid_json_message(exc, content, meta, max_output_tokens, num_ctx)
            ) from None

        if not isinstance(result, dict):
            response_log["parsed_type"] = type(result).__name__
            raise ValueError("Ollama response JSON must be an object.")

        response_log["parsed_result"] = result
        write_vlm_log(
            call_id=cid,
            provider="ollama",
            model=model,
            status="ok",
            duration_ms=elapsed_ms(started),
            request=request_log,
            response=response_log,
        )
        return result, usage
    except Exception as exc:
        write_vlm_log(
            call_id=cid,
            provider="ollama",
            model=model,
            status="error",
            duration_ms=elapsed_ms(started),
            request=request_log,
            response=response_log,
            error={"type": type(exc).__name__, "message": str(exc)},
        )
        raise
