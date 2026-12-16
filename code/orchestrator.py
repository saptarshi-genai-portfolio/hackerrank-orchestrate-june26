"""Step 5 orchestration: compose steps 1-5 for one claim row."""

from code.guardrails import apply_guardrails
from code.prompt_builder import build_review_prompt
from code.record_processor import DATASET_ROOT, process_record
from code.vlm_client import call_vlm


_HISTORY_FIELDS = (
    "past_claim_count",
    "rejected_claim",
    "last_90_days_claim_count",
    "history_flags",
)


def _lookup_cached_vlm(vlm_cache, user_id):
    """Lookup a cached VLM response by user_id, tolerant of str/int key mismatches."""
    if user_id in vlm_cache:
        return vlm_cache[user_id]
    # Try string/int alternates (JSON/pandas may normalize types differently).
    alt = str(user_id)
    if alt in vlm_cache:
        return vlm_cache[alt]
    try:
        alt_int = int(user_id)
    except (TypeError, ValueError):
        return None
    return vlm_cache.get(alt_int)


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
        user_history = {field: row.get(field) for field in _HISTORY_FIELDS}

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
