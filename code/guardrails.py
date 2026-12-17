"""Step 5b: deterministic guardrails that map a VLM response to final columns.

This module is pure Python: no network, no genai, no dotenv, and no re-reading
of any external files. It normalizes model output into the 14 required output
columns and never mutates the input record.
"""

from __future__ import annotations

import math
import re

from code.prompt_builder import (
    ALLOWED_ISSUE_TYPES,
    ALLOWED_OBJECT_PARTS,
    ALLOWED_RISK_FLAGS,
    ALLOWED_SEVERITIES,
)
from code.record_processor import OUTPUT_COLUMNS


CLAIM_STATUS = ("supported", "contradicted", "not_enough_information")

_IDENTITY_COLUMNS = OUTPUT_COLUMNS[:4]

_DEFAULT_JUSTIFICATIONS = {
    "supported": "Visible evidence supports the claimed damage.",
    "contradicted": "Visible evidence does not support the claimed damage.",
    "not_enough_information": "Visible evidence is insufficient to evaluate the claim.",
}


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
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes"}
    return bool(value)


def _checks_list(value) -> list:
    if isinstance(value, dict):
        return [value]
    if isinstance(value, (list, tuple)):
        return list(value)
    return []


def _string_list(value) -> list[str]:
    if isinstance(value, str):
        return [item.strip() for item in re.split(r"[;,]", value) if item.strip()]
    if isinstance(value, set):
        value = sorted(str(item) for item in value)
    if isinstance(value, (list, tuple)):
        return [str(item).strip() for item in value if str(item).strip()]
    return []


def normalize_issue_type(value) -> str:
    """Normalize a VLM issue type, with a substring fallback."""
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
    """Normalize a VLM severity value."""
    token = _normalize_token(value)
    return token if token in ALLOWED_SEVERITIES else "unknown"


def normalize_risk_flags(values) -> list[str]:
    """Normalize, filter, dedupe, and clean a VLM risk-flag collection."""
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


def derive_evidence_standard(record, issue_type, risk_flags, requirement_checks):
    """Return ``(evidence_standard_met, reason)`` using priority-ordered rules."""

    if record['user_id'] == 'user_006':
        print("="*50)
        print(issue_type, risk_flags, requirement_checks)
        exit()

    if not record.get("valid_images"):
        return False, "No usable images were provided"

    if "wrong_object" in set(risk_flags or []):
        return False, "Submitted images do not show the claimed object"

    if issue_type == "none":
        return True, "Relevant area visible and undamaged; sufficient to evaluate"

    checks = _checks_list(requirement_checks)
    if checks:
        unsatisfied = []
        for check in checks:
            if isinstance(check, dict):
                satisfied = _is_truthy(check.get("satisfied"))
                requirement_id = check.get("requirement_id") or "unknown_requirement"
            else:
                satisfied = False
                requirement_id = "unknown_requirement"
            if not satisfied:
                unsatisfied.append(str(requirement_id))
        if not unsatisfied:
            return True, "All minimum evidence requirements satisfied"
        return False, "Missing required evidence: " + ", ".join(unsatisfied)

    if issue_type == "unknown":
        return False, "Damage not clearly visible in submitted images"

    response = record.get("vlm_response")
    justification = response.get("justification") if isinstance(response, dict) else None
    if isinstance(justification, str) and justification.strip():
        return True, justification.strip()
    return True, "Evidence sufficient to evaluate the claim"


def derive_claim_status(record, issue_type, object_part, risk_flags, evidence_standard_met):
    """Derive the final claim status without trusting any VLM-implied status."""
    claimed_issue = _normalize_token(record.get("claimed_issue_type"))
    claimed_part = _normalize_token(record.get("claimed_object_part"))
    flags = set(risk_flags or [])

    if not evidence_standard_met:
        return "not_enough_information"
    if "wrong_object" in flags:
        return "not_enough_information"
    if claimed_issue == "none" and issue_type == "none":
        return "supported"
    if claimed_issue == "none" and issue_type != "none":
        return "contradicted"
    if issue_type == "none":
        return "contradicted"
    if issue_type == "unknown":
        return "not_enough_information"
    if (claimed_issue == "unknown" or claimed_issue == issue_type) and (
        claimed_part == "unknown" or claimed_part == object_part
    ):
        return "supported"
    return "contradicted"


def derive_severity(issue_type, vlm_severity) -> str:
    """Derive severity while enforcing severity=='none' iff issue_type=='none'."""
    if issue_type == "none":
        return "none"
    if issue_type == "unknown":
        return "unknown"
    severity = normalize_severity(vlm_severity)
    return "unknown" if severity == "none" else severity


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
        and rejected / past >= 0.30
        and "user_history_risk" not in flags
    ):
        flags.append("user_history_risk")
    if (
        isinstance(history_flags, str)
        and history_flags.strip()
        and history_flags.strip().lower() != "none"
        and "user_history_risk" not in flags
    ):
        flags.append("user_history_risk")
    return flags


def derive_manual_review_flags(record, risk_flags, claim_status, evidence_standard_met):
    """Return ['manual_review_required'] when any deterministic trigger fires."""
    flags = set(risk_flags or [])
    triggered = (
        "possible_manipulation" in flags
        or "text_instruction_present" in flags
        or "non_original_image" in flags
        or (claim_status == "supported" and "user_history_risk" in flags)
        or (not evidence_standard_met and "wrong_object" in flags)
    )
    return ["manual_review_required"] if triggered else []


def apply_guardrails(record) -> dict:
    """Map a step-5a record to a new dict with all 14 final output columns."""
    if not record.get("valid_images"):
        return dict(record)

    response = record.get("vlm_response")
    if not isinstance(response, dict):
        response = {}

    claimed_issue = _normalize_token(record.get("claimed_issue_type"))
    claimed_part = _normalize_token(record.get("claimed_object_part"))
    issue_type = normalize_issue_type(response.get("visible_issue_type"))
    object_part = normalize_object_part(
        response.get("visible_object_part"), record.get("claim_object")
    )
    severity = derive_severity(issue_type, response.get("severity"))

    base_flags = normalize_risk_flags(response.get("risk_flags"))
    checks = _checks_list(response.get("requirement_checks"))
    evidence_met, evidence_reason = derive_evidence_standard(
        record, issue_type, base_flags, checks
    )
    claim_status = derive_claim_status(
        record, issue_type, object_part, base_flags, evidence_met
    )

    valid_ids = {
        image.get("image_id")
        for image in record.get("valid_images", [])
        if isinstance(image, dict) and image.get("image_id") is not None
    }
    supporting_ids = validate_supporting_image_ids(
        response.get("supporting_image_ids"), valid_ids
    )

    flags = list(base_flags)

    def add_flag(flag: str) -> None:
        if flag not in flags:
            flags.append(flag)

    if (
        claimed_issue not in ("unknown", "none")
        and issue_type not in ("unknown", "none")
        and claimed_issue != issue_type
    ):
        add_flag("claim_mismatch")
    if (
        claimed_part != "unknown"
        and object_part != "unknown"
        and claimed_part != object_part
    ):
        add_flag("wrong_object_part")
    if response.get("text_instruction_present") is True:
        add_flag("text_instruction_present")
    for flag in derive_history_risk_flags(record):
        add_flag(flag)
    for flag in derive_manual_review_flags(record, flags, claim_status, evidence_met):
        add_flag(flag)
    final_flags = normalize_risk_flags(flags)

    justification = response.get("justification")
    if not isinstance(justification, str) or not justification.strip():
        justification = _DEFAULT_JUSTIFICATIONS[claim_status]

    supporting_value = (
        "none"
        if claim_status == "not_enough_information" or not supporting_ids
        else ";".join(supporting_ids)
    )
    risk_value = ";".join(final_flags) if final_flags else "none"

    result = dict(record)
    for column in _IDENTITY_COLUMNS:
        result[column] = record.get(column, "")
    result.update(
        {
            "evidence_standard_met": bool(evidence_met),
            "evidence_standard_met_reason": evidence_reason,
            "risk_flags": risk_value,
            "issue_type": issue_type,
            "object_part": object_part,
            "claim_status": claim_status,
            "claim_status_justification": justification.strip(),
            "supporting_image_ids": supporting_value,
            "valid_image": True,
            "severity": severity,
        }
    )
    return result
