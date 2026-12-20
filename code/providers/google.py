"""Google Gemini provider adapter for structured multimodal claim review."""

from __future__ import annotations

import json
import os

from code.providers import (
    VLMEmptyResponse,
    VLMInvalidJSON,
    normalize_image,
    parse_data_url,
    resolve_response_schema,
)
from code.providers.debug_log import (
    elapsed_ms,
    new_call_id,
    start_timer,
    summarize_image_bytes,
    summarize_schema,
    write_vlm_log,
)

DEFAULT_GEMINI_MODEL = "gemini-3.1-flash-lite"
DEFAULT_GEMINI_MAX_IMAGE_DIM = 1024
_THINKING_MIN_MAX_OUTPUT_TOKENS = 8192

# Model families with a configurable thinking budget.
_THINKING_MODEL_MARKERS = ("gemini-2.5", "gemini-3")


def _gemini_max_image_dim() -> int:
    """Read GEMINI_MAX_IMAGE_DIM; default 1024; 0 disables resizing."""
    raw = (os.getenv("GEMINI_MAX_IMAGE_DIM") or "").strip()
    if not raw:
        return DEFAULT_GEMINI_MAX_IMAGE_DIM
    try:
        value = int(raw)
    except (TypeError, ValueError):
        raise ValueError("GEMINI_MAX_IMAGE_DIM must be a non-negative integer.") from None
    if value < 0:
        raise ValueError("GEMINI_MAX_IMAGE_DIM must be a non-negative integer.")
    return value


def _to_parts(
    user_content: list[dict], types, *, max_image_dim: int = 0
) -> tuple[list, list[dict]]:
    """Convert prompt-builder content blocks to Gemini parts and redacted log entries."""
    parts = []
    log_parts = []
    for block in user_content:
        block_type = block.get("type")
        if block_type == "text":
            text = block["text"]
            parts.append(types.Part.from_text(text=text))
            log_parts.append({"type": "text", "text": text})
        elif block_type == "image_url":
            mime_type, raw = parse_data_url(block["image_url"]["url"])
            sent_mime, sent_raw, img_meta = normalize_image(
                mime_type, raw, max_image_dim
            )
            parts.append(types.Part.from_bytes(data=sent_raw, mime_type=sent_mime))
            log_entry = summarize_image_bytes(sent_mime, sent_raw)
            log_entry.update(img_meta)
            log_parts.append({"type": "image", **log_entry})
        else:
            raise ValueError(f"Unsupported prompt content type: {block_type!r}")
    return parts, log_parts


def _supports_thinking(model: str) -> bool:
    """Whether the selected model family exposes a thinking budget."""
    name = str(model).strip().lower()
    return any(marker in name for marker in _THINKING_MODEL_MARKERS)


def _thinking_config(model: str, types):
    """Build a thinking config only when the model supports it and env is set."""
    raw = os.getenv("GEMINI_THINKING_BUDGET")
    if not raw or not _supports_thinking(model):
        return None, None
    try:
        budget = int(raw)
    except (TypeError, ValueError):
        return None, None
    if budget < 0:
        return None, None
    return types.ThinkingConfig(thinking_budget=budget), budget


def call(
    prompt: dict, *, max_output_tokens: int, call_id: str | None = None
) -> tuple[dict, dict | None]:
    """Send ``prompt`` to Google Gemini once and return ``(result_dict, usage)``."""
    cid = call_id or new_call_id()
    started = start_timer()
    model = None
    request_log: dict = {"max_output_tokens": max_output_tokens}
    response_log: dict | None = None

    try:
        api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
        if not api_key:
            raise ValueError("GEMINI_API_KEY is required when using the google provider.")

        from google import genai
        from google.genai import types

        response_schema = resolve_response_schema(prompt)
        model = (os.getenv("GEMINI_MODEL") or "").strip() or DEFAULT_GEMINI_MODEL

        thinking_config, thinking_budget = _thinking_config(model, types)
        # Thinking models share max_output_tokens between hidden thinking and JSON
        # output; ensure headroom when neither thinking budget nor max output
        # tokens is explicitly configured in the environment.
        effective_max_output_tokens = max_output_tokens
        has_explicit_max_tokens = bool((os.getenv("LLM_MAX_OUTPUT_TOKENS") or "").strip())
        if (
            _supports_thinking(model)
            and thinking_config is None
            and not has_explicit_max_tokens
        ):
            effective_max_output_tokens = max(
                max_output_tokens, _THINKING_MIN_MAX_OUTPUT_TOKENS
            )

        config_kwargs = {
            "system_instruction": prompt["system_prompt"],
            "response_mime_type": "application/json",
            "response_json_schema": response_schema,
            "temperature": 0,
            "candidate_count": 1,
            "max_output_tokens": effective_max_output_tokens,
        }
        if thinking_config is not None:
            config_kwargs["thinking_config"] = thinking_config
        config = types.GenerateContentConfig(**config_kwargs)

        max_image_dim = _gemini_max_image_dim()
        contents, log_parts = _to_parts(
            prompt["user_content"], types, max_image_dim=max_image_dim
        )
        request_log = {
            "system_prompt": prompt["system_prompt"],
            "contents": log_parts,
            "temperature": 0,
            "candidate_count": 1,
            "max_output_tokens": effective_max_output_tokens,
            "max_image_dim": max_image_dim,
            "thinking_budget": thinking_budget,
            "response_schema": summarize_schema(response_schema),
        }

        client = genai.Client()
        response = client.models.generate_content(
            model=model,
            contents=contents,
            config=config,
        )

        usage = None
        thoughts_tokens = None
        usage_meta = getattr(response, "usage_metadata", None)
        if usage_meta is not None:
            thoughts_tokens = getattr(usage_meta, "thoughts_token_count", None)
            usage = {
                key: getattr(usage_meta, key, None)
                for key in (
                    "prompt_token_count",
                    "candidates_token_count",
                    "total_token_count",
                )
            }

        candidates = getattr(response, "candidates", None)
        finish_reason = (
            str(getattr(candidates[0], "finish_reason", None))
            if candidates
            else None
        )

        parsed = getattr(response, "parsed", None)
        text = getattr(response, "text", None)
        response_log = {
            "has_parsed": parsed is not None,
            "finish_reason": finish_reason,
            "thoughts_token_count": thoughts_tokens,
            "raw_text": text if isinstance(text, str) else None,
            "usage": usage,
        }

        if parsed is not None:
            result = parsed.model_dump() if hasattr(parsed, "model_dump") else parsed
        else:
            if not text:
                raise VLMEmptyResponse(
                    f"Gemini returned an empty response "
                    f"(finish_reason={finish_reason!r}, thoughts_tokens={thoughts_tokens!r}, "
                    f"max_output_tokens={effective_max_output_tokens})."
                )
            try:
                result = json.loads(text)
            except (TypeError, ValueError) as exc:
                detail = (
                    f", error={exc.msg!r} at line {exc.lineno} col {exc.colno}"
                    if isinstance(exc, json.JSONDecodeError)
                    else ""
                )
                raise VLMInvalidJSON(
                    "Gemini returned invalid JSON "
                    f"(finish_reason={finish_reason!r}, thoughts_tokens={thoughts_tokens!r}, "
                    f"max_output_tokens={effective_max_output_tokens}, "
                    f"text_len={len(text)}{detail})."
                ) from None

        if not isinstance(result, dict):
            response_log["parsed_type"] = type(result).__name__
            raise ValueError("Gemini response JSON must be an object.")

        response_log["parsed_result"] = result
        write_vlm_log(
            call_id=cid,
            provider="google",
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
            provider="google",
            model=model,
            status="error",
            duration_ms=elapsed_ms(started),
            request=request_log,
            response=response_log,
            error={"type": type(exc).__name__, "message": str(exc)},
        )
        raise
