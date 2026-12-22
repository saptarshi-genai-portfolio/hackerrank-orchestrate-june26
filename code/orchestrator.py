"""Step 5 orchestration: compose steps 1-5 for one claim row."""

from __future__ import annotations

import hashlib
import json

from code.guardrails import apply_guardrails
from code.prompt_builder import SYSTEM_PROMPT, build_review_prompt
from code.record_processor import DATASET_ROOT, process_record
from code.schemas import USER_HISTORY_FIELDS
from code.vlm_client import call_vlm


def row_cache_key(record) -> str:
    """Stable cache key: claim identity + exact submission + prompt version.

    Including the prompt hash prevents stale VLM responses from being reused
    after a prompt change. Including image_paths and the transcript prevents
    collisions when the same user_id submits multiple distinct claims.
    """
    payload = {
        "claim_object": str(record.get("claim_object", "")),
        "image_paths": str(record.get("image_paths", "")),
        "user_claim": str(record.get("user_claim", "")),
        "user_id": str(record.get("user_id", "")),
    }
    row_digest = hashlib.sha1(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()[:12]
    prompt_digest = hashlib.sha1(SYSTEM_PROMPT.encode("utf-8")).hexdigest()[:8]
    return f"{payload['user_id']}:{row_digest}:{prompt_digest}"


def _lookup_cached_vlm(vlm_cache, record_or_id):
    """Lookup a cached VLM response by row key, with legacy user_id fallback."""
    if isinstance(record_or_id, dict):
        key = row_cache_key(record_or_id)
        if key in vlm_cache:
            return vlm_cache[key]
        user_id = record_or_id.get("user_id")
        # Legacy caches predate row keys and store one response per user_id.
        if user_id in vlm_cache and not any(
            isinstance(k, str) and k.count(":") == 2 for k in vlm_cache
        ):
            return vlm_cache[user_id]
        return None
    user_id = record_or_id
    for candidate in (user_id, str(user_id)):
        if candidate in vlm_cache:
            return vlm_cache[candidate]
    try:
        return vlm_cache.get(int(user_id))
    except (TypeError, ValueError):
        return None


def review_claim(
    row,
    evidence_requirements,
    dataset_root=DATASET_ROOT,
    *,
    user_history=None,
    vlm_cache=None,
):
    """Run one row through steps 1-5 and attach the VLM response.

    Fallback-detection invariant: ``process_record`` returns ``fallback_output``
    (which has no ``valid_images`` key) when no image is usable; every
    in-progress record has a non-empty ``valid_images`` list. Therefore a falsy
    ``record.get("valid_images")`` means "short-circuit before steps 4-5".

    When ``vlm_cache`` is provided (a dict keyed by user_id), the VLM call is
    bypassed and the cached response is used instead.
    """

    # Step 1-3: Build record
    record = process_record(row, evidence_requirements, dataset_root)

    if not record.get("valid_images"):
        return record

    if user_history is None:
        user_history = {field: row.get(field) for field in USER_HISTORY_FIELDS}

    if vlm_cache is not None:
        cached = _lookup_cached_vlm(vlm_cache, record.get("user_id"))
        if cached is None:
            raise KeyError(
                f"No cached VLM response found for user_id={record.get('user_id')!r}"
            )
        # Cache values are the vlm_response payload (as stored in the JSONL sidecar).
        record["vlm_response"] = cached
    else:
        # Step 5a: Single VLM call (structured JSON output)
        prompt = build_review_prompt(
            user_claim=record["user_claim"],
            claim_object=record["claim_object"],
            claimed_issue_type=record["claimed_issue_type"],
            claimed_object_part=record["claimed_object_part"],
            applicable_requirements=record["applicable_requirements"],
            user_history=user_history,
            valid_images=record["valid_images"],
        )
        record["vlm_response"] = call_vlm(prompt)

    # Step 5b: normalize the VLM response into the final 14 columns.
    return apply_guardrails(record)
