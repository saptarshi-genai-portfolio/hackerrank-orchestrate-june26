"""Step 5a: multi-provider VLM call boundary with structured JSON output.

This module owns the shared API boundary: dotenv loading, provider selection,
request spacing, token-usage capture, and common exception types. It does not
build prompts and never reads a claim record. There are no retries and no
concurrency here.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai  # Re-exported seam for tests patching vlm_client.genai.Client

from code.providers import (
    VLMEmptyResponse,
    VLMInvalidJSON,
    google as google_provider,
    ollama as ollama_provider,
    parse_data_url as _parse_data_url,
)
from code.providers.debug_log import elapsed_ms, new_call_id, start_timer, write_vlm_log


# Monkeypatchable seam for the shipped code/.env location.
_MODULE_ENV_PATH = Path(__file__).resolve().parent / ".env"

# Module-level rate-limit state. This is intentionally NOT thread-safe; add a
# lock before introducing concurrent calls.
_last_call_time = None
_now = time.monotonic
_sleep = time.sleep

# Token usage from the most recent call, for the evaluation report.
last_usage: dict | None = None

_DEFAULT_MAX_OUTPUT_TOKENS = 2048
_DEFAULT_PROVIDER = "google"

_PROVIDERS = {
    "google": google_provider.call,
    "ollama": ollama_provider.call,
}
SUPPORTED_PROVIDERS: tuple[str, ...] = tuple(_PROVIDERS.keys())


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


def _request_interval() -> float:
    """Read LLM_REQUEST_INTERVAL at call time; default 6 seconds; 0 disables."""
    raw = (os.getenv("LLM_REQUEST_INTERVAL") or "").strip()
    if not raw:
        return 6.0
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


def resolve_provider(provider: str | None = None) -> str:
    """Resolve the provider from an explicit override or ``DEFAULT_PROVIDER``.

    Missing or blank values fall back to ``"google"``. Any unrecognized value
    raises a secret-free ``ValueError`` listing the allowed providers.
    """
    raw = provider if provider is not None else os.getenv("DEFAULT_PROVIDER")
    normalized = (raw or "").strip().lower()
    if not normalized:
        return _DEFAULT_PROVIDER
    if normalized not in _PROVIDERS:
        allowed = ", ".join(_PROVIDERS)
        raise ValueError(f"Unsupported provider. Allowed values: {allowed}.")
    return normalized


def call_vlm(prompt: dict, *, provider: str | None = None) -> dict:
    """Send ``prompt`` to the selected VLM provider once and return a JSON dict.

    Uses ``provider`` when given; otherwise reads ``DEFAULT_PROVIDER`` (falling
    back to ``"google"`` when missing or blank). Captures normalized token usage
    in ``last_usage``; does not retry.
    """
    global last_usage
    last_usage = None

    call_id = new_call_id()
    started = start_timer()
    _load_env()
    try:
        selected = resolve_provider(provider)
    except Exception as exc:
        write_vlm_log(
            call_id=call_id,
            provider=None,
            model=None,
            status="error",
            duration_ms=elapsed_ms(started),
            request={"override_supplied": provider is not None},
            error={"type": type(exc).__name__, "message": str(exc)},
        )
        raise

    _wait_for_interval(_request_interval())

    result, usage = _PROVIDERS[selected](
        prompt, max_output_tokens=_max_output_tokens(), call_id=call_id
    )
    last_usage = usage
    return result
