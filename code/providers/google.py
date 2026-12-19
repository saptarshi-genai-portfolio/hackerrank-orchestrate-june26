"""Google Gemini provider adapter for structured multimodal claim review."""

from __future__ import annotations

import json
import os

from code.providers import (
    VLMEmptyResponse,
    VLMInvalidJSON,
    parse_data_url,
    resolve_response_schema,
)

DEFAULT_GEMINI_MODEL = "gemini-3.1-flash-lite"

# Model families with a configurable thinking budget.
_THINKING_MODEL_MARKERS = ("gemini-2.5", "gemini-3")


def _to_parts(user_content: list[dict], types) -> list:
    """Convert prompt-builder content blocks to Gemini parts, preserving order."""
    parts = []
    for block in user_content:
        block_type = block.get("type")
        if block_type == "text":
            parts.append(types.Part.from_text(text=block["text"]))
        elif block_type == "image_url":
            mime_type, raw = parse_data_url(block["image_url"]["url"])
            parts.append(types.Part.from_bytes(data=raw, mime_type=mime_type))
        else:
            raise ValueError(f"Unsupported prompt content type: {block_type!r}")
    return parts


def _supports_thinking(model: str) -> bool:
    """Whether the selected model family exposes a thinking budget."""
    name = str(model).strip().lower()
    return any(marker in name for marker in _THINKING_MODEL_MARKERS)


def _thinking_config(model: str, types):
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


def call(prompt: dict, *, max_output_tokens: int) -> tuple[dict, dict | None]:
    """Send ``prompt`` to Google Gemini once and return ``(result_dict, usage)``."""
    api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
    if not api_key:
        raise ValueError("GEMINI_API_KEY is required when using the google provider.")

    from google import genai
    from google.genai import types

    response_schema = resolve_response_schema(prompt)
    model = (os.getenv("GEMINI_MODEL") or "").strip() or DEFAULT_GEMINI_MODEL

    client = genai.Client()
    config_kwargs = {
        "system_instruction": prompt["system_prompt"],
        "response_mime_type": "application/json",
        "response_json_schema": response_schema,
        "temperature": 0,
        "candidate_count": 1,
        "max_output_tokens": max_output_tokens,
    }
    thinking_config = _thinking_config(model, types)
    if thinking_config is not None:
        config_kwargs["thinking_config"] = thinking_config
    config = types.GenerateContentConfig(**config_kwargs)

    response = client.models.generate_content(
        model=model,
        contents=_to_parts(prompt["user_content"], types),
        config=config,
    )

    usage = None
    usage_meta = getattr(response, "usage_metadata", None)
    if usage_meta is not None:
        usage = {
            key: getattr(usage_meta, key, None)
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
    return result, usage
