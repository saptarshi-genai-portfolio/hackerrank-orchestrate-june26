"""Step 5b: deterministic validation of the model's final-column output.

This module is pure Python: no network, genai, dotenv, or re-reading of files.
The model supplies the decisions (valid_image, evidence_standard_met, and
claim_status); this module only normalizes enums, coerces booleans, enforces a
small set of hard invariants, filters supporting image IDs, and adds history and
risk flags. It never re-decides the claim from free-text model output.
"""

from __future__ import annotations

import json
import math
import re

from pydantic import ValidationError

from code.record_processor import OUTPUT_COLUMNS
from code.schemas import (
    ALLOWED_OBJECT_PARTS,
    ClaimStatus,
    IssueType,
    ReviewResponse,
    RiskFlag,
    Severity,
)

ALLOWED_ISSUE_TYPES = tuple(e.value for e in IssueType)
ALLOWED_SEVERITIES = tuple(e.value for e in Severity)
ALLOWED_CLAIM_STATUSES = tuple(e.value for e in ClaimStatus)
ALLOWED_RISK_FLAGS = tuple(e.value for e in RiskFlag)

CLAIM_STATUS = ALLOWED_CLAIM_STATUSES

_IDENTITY_COLUMNS = OUTPUT_COLUMNS[:4]

_DEFAULT_JUSTIFICATIONS = {
    "supported": "Visible evidence supports the claimed damage.",
    "contradicted": "Visible evidence does not support the claimed damage.",
    "not_enough_information": "Visible evidence is insufficient to evaluate the claim.",
}
_FAILSAFE_EVIDENCE_REASON = "No usable VLM result was available to evaluate the claim."
_FAILSAFE_JUSTIFICATION = "The claim could not be evaluated from the available evidence."
_NO_EVIDENCE_REASON = "The submitted images do not provide enough detail to evaluate the claim."
_ENOUGH_EVIDENCE_REASON = "The submitted images provide enough detail to evaluate the claim."


def _normalize_token(value) -> str:
    """Lowercase a value and turn spaces/hyphens into single underscores."""
    if value is None:
        return ""
    text = str(value).strip().lower()
    text = re.sub(r"[\s\-]+", "_", text)
    return re.sub(r"_+", "_", text).strip("_")


def _as_number(value):
    """Return a finite float, or None for missing/NaN/non-numeric values."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        return None if math.isnan(number) or math.isinf(number) else number
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            number = float(text)
        except ValueError:
            return None
        return None if math.isnan(number) or math.isinf(number) else number
    return None


def _is_truthy(value) -> bool:
    """Coerce a model value to bool; 'true'/'false' strings are accepted."""
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes"}
    return bool(value)


def _string_list(value) -> list[str]:
    if isinstance(value, str):
        return [item.strip() for item in re.split(r"[;,]", value) if item.strip()]
    if isinstance(value, set):
        return sorted(str(item).strip() for item in value if str(item).strip())
    if isinstance(value, (list, tuple)):
        return [str(item).strip() for item in value if str(item).strip()]
    return []


def normalize_issue_type(value) -> str:
    """Normalize a model issue type, with a substring fallback."""
    token = _normalize_token(value)
    if token in ALLOWED_ISSUE_TYPES:
        return token
    for allowed in ALLOWED_ISSUE_TYPES:
        if allowed != "unknown" and allowed in token:
            return allowed
    return "unknown"


def normalize_object_part(value, claim_object) -> str:
    """Normalize an object part against the allowed set for this object only."""
    token = _normalize_token(value)
    allowed_parts = ALLOWED_OBJECT_PARTS.get(_normalize_token(claim_object), ())
    return token if token in allowed_parts else "unknown"


def normalize_severity(value) -> str:
    """Normalize a model severity value."""
    token = _normalize_token(value)
    return token if token in ALLOWED_SEVERITIES else "unknown"


def normalize_claim_status(value) -> str:
    """Normalize a model claim status; anything invalid is not enough information."""
    token = _normalize_token(value)
    return token if token in ALLOWED_CLAIM_STATUSES else "not_enough_information"


def normalize_risk_flags(values) -> list[str]:
    """Normalize, filter, dedupe, and clean a model risk-flag collection."""
    flags = []
    for raw in _string_list(values):
        token = _normalize_token(raw)
        if token in ALLOWED_RISK_FLAGS and token not in flags:
            flags.append(token)
    if len(flags) > 1 and "none" in flags:
        flags.remove("none")
    return flags or ["none"]


def validate_supporting_image_ids(ids, valid_ids) -> list[str]:
    """Keep only supporting IDs that actually came from valid_images."""
    valid = {str(image_id) for image_id in valid_ids}
    kept = []
    for image_id in _string_list(ids):
        if image_id in valid and image_id not in kept:
            kept.append(image_id)
    return kept


def derive_history_risk_flags(record) -> list[str]:
    """Return risk flags implied by claim history only."""
    flags = []
    last_90 = _as_number(record.get("last_90_days_claim_count"))
    past = _as_number(record.get("past_claim_count"))
    rejected = _as_number(record.get("rejected_claim"))
    history_flags = record.get("history_flags")

    if last_90 is not None and last_90 >= 5:
        flags.append("user_history_risk")
    if (
        past is not None
        and past > 0
        and rejected is not None
        and rejected >= 2
        and rejected / past >= 0.30
        and "user_history_risk" not in flags
    ):
        flags.append("user_history_risk")
    for raw_flag in _string_list(history_flags):
        token = _normalize_token(raw_flag)
        if not token or token == "none":
            continue
        if token == "manual_review_required":
            if "manual_review_required" not in flags:
                flags.append("manual_review_required")
        elif "user_history_risk" not in flags:
            flags.append("user_history_risk")
    return flags


def _with_output_columns(record, **values) -> dict:
    """Copy the record and fill all 14 output columns without mutating it."""
    result = dict(record)
    result.update(values)
    for column in _IDENTITY_COLUMNS:
        result[column] = record.get(column)
    return result


def _fail_safe(record) -> dict:
    """Safe output when the model result is missing or unparsable."""
    return _with_output_columns(
        record,
        evidence_standard_met=False,
        evidence_standard_met_reason=_FAILSAFE_EVIDENCE_REASON,
        risk_flags="manual_review_required",
        issue_type="unknown",
        object_part="unknown",
        claim_status="not_enough_information",
        claim_status_justification=_FAILSAFE_JUSTIFICATION,
        supporting_image_ids="none",
        valid_image=False,
        severity="unknown",
    )


def apply_guardrails(record) -> dict:
    """Validate a step-5a record into the final 14 output columns.

    The model's claim_status, evidence_standard_met, and valid_image values are
    treated as the decisions. Only the documented hard invariants are repaired;
    soft disagreements with the claim add flags but never change the status.
    """
    if not isinstance(record, dict):
        record = {}

    valid_images = record.get("valid_images") or []
    if not valid_images:
        return _fail_safe(record)

    response = record.get("vlm_response")
    if isinstance(response, str):
        try:
            response = json.loads(response)
        except (TypeError, ValueError):
            return _fail_safe(record)
    if not isinstance(response, dict) or not response:
        return _fail_safe(record)

    try:
        validated = ReviewResponse.model_validate(response)
    except ValidationError:
        validated = None

    if validated is not None:
        issue_type = validated.issue_type.value
        object_part = normalize_object_part(validated.object_part, record.get("claim_object"))
        severity = validated.severity.value
        claim_status = validated.claim_status.value
        valid_image = validated.valid_image
        evidence_met = validated.evidence_standard_met
        evidence_reason = validated.evidence_standard_met_reason
        justification = validated.claim_status_justification
        raw_supporting_ids = validated.supporting_image_ids
        raw_risk_flags = [flag.value for flag in validated.risk_flags]
    else:
        issue_type = normalize_issue_type(response.get("issue_type"))
        object_part = normalize_object_part(response.get("object_part"), record.get("claim_object"))
        severity = normalize_severity(response.get("severity"))
        claim_status = normalize_claim_status(response.get("claim_status"))
        valid_image = _is_truthy(response.get("valid_image"))
        evidence_met = _is_truthy(response.get("evidence_standard_met"))
        evidence_reason = response.get("evidence_standard_met_reason")
        justification = response.get("claim_status_justification")
        raw_supporting_ids = response.get("supporting_image_ids")
        raw_risk_flags = response.get("risk_flags")

    if isinstance(evidence_reason, str) and evidence_reason.strip():
        evidence_reason = evidence_reason.strip()
    else:
        evidence_reason = _ENOUGH_EVIDENCE_REASON if evidence_met else _NO_EVIDENCE_REASON

    justification_missing = not isinstance(justification, str) or not justification.strip()
    justification = justification.strip() if not justification_missing else ""

    valid_ids = {
        image.get("image_id")
        for image in valid_images
        if isinstance(image, dict) and image.get("image_id") is not None
    }
    supporting_ids = validate_supporting_image_ids(raw_supporting_ids, valid_ids)
    flags = normalize_risk_flags(raw_risk_flags)
    fixed = set()

    # Hard invariants: repair the model output and request manual review.
    if not evidence_met:
        if claim_status != "not_enough_information":
            claim_status = "not_enough_information"
            fixed.add("status")
        if supporting_ids:
            supporting_ids = []
            fixed.add("supporting_image_ids")
    if claim_status == "supported" and issue_type in ("none", "unknown"):
        claim_status = "not_enough_information"
        fixed.add("status")
    if issue_type == "none" and severity != "none":
        severity = "none"
        fixed.add("severity")
    elif issue_type == "unknown" and severity != "unknown":
        severity = "unknown"
        fixed.add("severity")
    elif issue_type not in ("none", "unknown") and severity == "none":
        severity = "unknown"
        fixed.add("severity")
    if justification_missing:
        justification = _DEFAULT_JUSTIFICATIONS[claim_status]
        fixed.add("justification")

    if fixed:
        flags.append("manual_review_required")

    for flag in derive_history_risk_flags(record):
        if flag not in flags:
            flags.append(flag)

    # Soft checks: flag disagreements without overriding the model's status.
    claimed_issue = _normalize_token(record.get("claimed_issue_type")) or "unknown"
    claimed_part = _normalize_token(record.get("claimed_object_part")) or "unknown"
    if claim_status == "supported":
        if (
            issue_type != "unknown"
            and claimed_issue != "unknown"
            and issue_type != claimed_issue
        ):
            flags.append("claim_mismatch")
            flags.append("manual_review_required")
        if (
            object_part != "unknown"
            and claimed_part != "unknown"
            and object_part != claimed_part
        ):
            flags.append("wrong_object_part")
            flags.append("manual_review_required")
    elif claim_status == "contradicted":
        if (
            (
                issue_type not in ("none", "unknown")
                and claimed_issue != "unknown"
                and issue_type != claimed_issue
            )
            or "wrong_object" in flags
        ):
            flags.append("claim_mismatch")
            flags.append("manual_review_required")
    elif (
        claim_status == "not_enough_information"
        and issue_type == "unknown"
        and any(f in flags for f in ("wrong_angle", "cropped_or_obstructed"))
    ):
        flags.append("damage_not_visible")

    if any(
        flag in flags
        for flag in ("possible_manipulation", "text_instruction_present", "non_original_image")
    ) or (claim_status == "supported" and "user_history_risk" in flags):
        flags.append("manual_review_required")

    final_flags = normalize_risk_flags(flags)
    risk_value = ";".join(final_flags) if final_flags else "none"
    supporting_value = ";".join(supporting_ids) if supporting_ids else "none"

    return _with_output_columns(
        record,
        evidence_standard_met=bool(evidence_met),
        evidence_standard_met_reason=evidence_reason,
        risk_flags=risk_value,
        issue_type=issue_type,
        object_part=object_part,
        claim_status=claim_status,
        claim_status_justification=justification,
        supporting_image_ids=supporting_value,
        valid_image=bool(valid_image),
        severity=severity,
    )
