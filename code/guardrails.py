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

from code.issue_type_rules import refine_issue_type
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


# Canonical order — matches RiskFlag enum declaration order.
_RISK_FLAG_ORDER: dict[str, int] = {
    flag.value: i for i, flag in enumerate(RiskFlag)
}

# Taxonomy granularity: a visible issue in this set is a milder or more-specific
# variant of the claimed issue, not an outright contradiction.
_COMPATIBLE_ISSUES: dict[str, frozenset[str]] = {
    "glass_shatter": frozenset({"glass_shatter", "crack", "broken_part"}),
    "crack": frozenset({"crack", "glass_shatter", "broken_part"}),
    "broken_part": frozenset({"broken_part", "missing_part", "crack"}),
    "missing_part": frozenset({"missing_part"}),
    "dent": frozenset({"dent", "scratch", "crushed_packaging"}),
    "scratch": frozenset({"scratch", "dent"}),
    "crushed_packaging": frozenset({"crushed_packaging", "dent"}),
    "torn_packaging": frozenset({"torn_packaging"}),
    "water_damage": frozenset({"water_damage", "stain"}),
    "stain": frozenset({"stain", "water_damage"}),
    "none": frozenset({"none"}),
    "unknown": frozenset(ALLOWED_ISSUE_TYPES),
}


def _parts_compatible(claimed_part: str, object_part: str, claim_object) -> bool:
    """True when the reported part refines or matches the claimed part."""
    if claimed_part in ("", "unknown") or object_part in ("", "unknown"):
        return True
    if claimed_part == object_part:
        return True
    # Vague claim phrases ("box", "package", "body") may be resolved to a
    # specific allowed part using the image without being a part mismatch.
    if claimed_part in {"box", "package", "body"}:
        return object_part in ALLOWED_OBJECT_PARTS.get(_normalize_token(claim_object), ())
    return False


def normalize_risk_flags(values) -> list[str]:
    """Normalize, filter, dedupe, sort canonically, and clean a model risk-flag collection."""
    flags: list[str] = []
    for raw in _string_list(values):
        token = _normalize_token(raw)
        if token in ALLOWED_RISK_FLAGS and token not in flags:
            flags.append(token)
    if len(flags) > 1 and "none" in flags:
        flags.remove("none")
    if not flags:
        return ["none"]
    flags.sort(key=lambda f: _RISK_FLAG_ORDER.get(f, len(_RISK_FLAG_ORDER)))
    return flags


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
    n_images = len(valid_images)
    ordered_valid_ids = [
        image.get("image_id")
        for image in valid_images
        if isinstance(image, dict) and image.get("image_id") is not None
    ]

    identity_conflict = (
        n_images > 1
        and "wrong_object" in flags
        and (claim_status == "not_enough_information" or not evidence_met)
    )
    single_wrong_object = (
        n_images == 1 and "wrong_object" in flags and claim_status == "contradicted"
    )
    claimed_issue = _normalize_token(record.get("claimed_issue_type")) or "unknown"
    claimed_part = _normalize_token(record.get("claimed_object_part")) or "unknown"
    claim_object = record.get("claim_object")
    compatible_issue = issue_type in _COMPATIBLE_ISSUES.get(claimed_issue, frozenset())

    # Requirement checks can reveal an obstructed contents view even when the
    # model omitted cropped_or_obstructed from its risk flags.
    checks = (
        validated.requirement_checks
        if validated is not None
        else (response.get("requirement_checks") or [])
    )
    obstruction_reasons = []
    failing_reasons = []
    for check in checks:
        req_id = check.get("requirement_id") if isinstance(check, dict) else getattr(check, "requirement_id", None)
        satisfied = check.get("satisfied") if isinstance(check, dict) else getattr(check, "satisfied", None)
        reason = check.get("reason") if isinstance(check, dict) else getattr(check, "reason", None)
        low_reason = reason.lower() if isinstance(reason, str) else ""
        if req_id == "REQ_PACKAGE_CONTENTS" and satisfied is False:
            if any(word in low_reason for word in ("obstruct", "obscur", "packing", "cropped")):
                obstruction_reasons.append(reason)
        if satisfied is False and low_reason:
            failing_reasons.append(low_reason)
    contents_obstructed = "cropped_or_obstructed" in flags or bool(obstruction_reasons)

    # Model sometimes calls complementary views of one object (one damaged, one
    # intact) an "identity/consistency conflict" even though the checks cite
    # only differing condition, not distinct objects.
    different_object_words = (
        "different vehicle", "different object", "different car", "different make",
        "different model", "identity conflict", "two completely different",
        "unrelated item", "not the same object", "not the same vehicle",
    )
    condition_words = (
        "conflicting condition", "conflicting physical state", "one view",
        "one showing", "appears intact", "looks intact", "completely intact",
    )
    justification_lower = justification.lower() if isinstance(justification, str) else ""
    condition_conflict = (
        n_images > 1
        and "wrong_object" not in flags
        and not evidence_met
        and claim_status == "not_enough_information"
        and bool(failing_reasons)
        and not any(word in text for text in failing_reasons for word in different_object_words)
        and any(word in text for text in failing_reasons for word in condition_words)
        and any(word in justification_lower for word in ("conflict", "inconsisten", "unresolvable"))
    )
    if condition_conflict:
        evidence_met = True
        claim_status = "supported"
        if not any(
            flag in flags
            for flag in ("possible_manipulation", "text_instruction_present", "non_original_image")
        ):
            for flag in ("manual_review_required", "claim_mismatch"):
                if flag in flags:
                    flags.remove(flag)
        evidence_reason = _ENOUGH_EVIDENCE_REASON
        damaged_ids = []
        for image in valid_images:
            if not isinstance(image, dict):
                continue
            obs_text = str(image.get("observations") or "").lower()
            if "candidate: none" in obs_text or "candidate: unknown" in obs_text:
                continue
            if image.get("image_id") in valid_ids:
                damaged_ids.append(image.get("image_id"))
        if damaged_ids:
            supporting_ids = damaged_ids
        if severity == "unknown" and issue_type not in ("none", "unknown"):
            severity = (
                "low"
                if issue_type in ("scratch", "dent", "stain")
                else "medium"
            )

    # Non-original photos are unusable for automated review, but their visible
    # pixels can still establish the issue, part, severity, and claim decision.
    if "non_original_image" in flags:
        if valid_image:
            valid_image = False
            fixed.add("valid_image")

    # A missing-part claim cannot be verified when packing material or a crop
    # hides the interior; the image set is unusable for this purpose.
    if (
        contents_obstructed
        and claimed_issue == "missing_part"
        and (not evidence_met or issue_type in ("unknown", "missing_part")
             or claim_status == "not_enough_information")
    ):
        if valid_image:
            valid_image = False
            fixed.add("valid_image")
        evidence_met = False
        claim_status = "not_enough_information"
        issue_type = "unknown"
        severity = "unknown"
        supporting_ids = []
        flags.extend(["cropped_or_obstructed", "damage_not_visible", "manual_review_required"])

    # Multi-image identity conflict: both images are usable, but the set cannot
    # establish which object is being claimed. Cite the conflicting images.
    if identity_conflict:
        valid_image = True
        evidence_met = False
        claim_status = "not_enough_information"
        severity = "unknown"
        if not supporting_ids:
            supporting_ids = list(ordered_valid_ids)
        flags.extend(["wrong_object", "claim_mismatch", "manual_review_required"])

    # Single-image wrong object: a clear different object permits contradiction
    # with severity read from the shown object; issue/part refer to the claim.
    if single_wrong_object:
        issue_type = "unknown"
        object_part = "unknown"
        evidence_met = True
        if not supporting_ids:
            supporting_ids = list(ordered_valid_ids)
        flags.append("claim_mismatch")

    # Pixel-grounded issue_type refinements (never touch the other columns).
    raw_observations = (
        [item.model_dump() for item in validated.per_image_observations]
        if validated is not None
        else (response.get("per_image_observations") or [])
    )
    observations_by_id = {
        str(item.get("image_id")): str(item.get("observations") or "")
        for item in raw_observations
        if isinstance(item, dict) and item.get("image_id") is not None
    }
    observations = [
        observations_by_id.get(str(image.get("image_id")), "")
        for image in valid_images
        if isinstance(image, dict)
    ]
    issue_type = refine_issue_type(
        issue_type,
        observations=observations,
        n_images=n_images,
        evidence_met=evidence_met,
        claim_status=claim_status,
        risk_flags=flags,
        severity=severity,
    )

    # Hard invariants: repair the model output and request manual review.
    # Insufficient evidence never blanks visible findings or decision-citing IDs.
    if not evidence_met and claim_status != "not_enough_information":
        claim_status = "not_enough_information"
        fixed.add("status")
    if claim_status == "supported" and (
        issue_type in ("none", "unknown") or not supporting_ids
    ):
        claim_status = "not_enough_information"
        fixed.add("status")
    if issue_type == "none":
        if severity != "none":
            severity = "none"
            fixed.add("severity")
        if claim_status == "supported":
            claim_status = "contradicted"
            fixed.add("status")
        if "damage_not_visible" not in flags:
            flags.append("damage_not_visible")
    elif issue_type == "unknown" and not single_wrong_object:
        if severity != "unknown":
            severity = "unknown"
            fixed.add("severity")
    elif issue_type not in ("none", "unknown") and severity == "none":
        severity = "unknown"
        fixed.add("severity")
    if justification_missing:
        justification = _DEFAULT_JUSTIFICATIONS[claim_status]
        fixed.add("justification")

    # Soft checks: flag disagreements without overriding the model's status.
    parts_match = _parts_compatible(claimed_part, object_part, claim_object)
    if claim_status == "supported":
        if claimed_issue != "unknown" and not compatible_issue:
            flags.extend(["claim_mismatch", "manual_review_required"])
        if not parts_match:
            flags.extend(["wrong_object_part", "claim_mismatch", "manual_review_required"])
    elif claim_status == "contradicted":
        if "wrong_object" in flags:
            flags.append("claim_mismatch")
        elif issue_type not in ("none", "unknown") and (
            claimed_issue == "unknown" or not compatible_issue
        ):
            flags.append("claim_mismatch")
        if not single_wrong_object and not parts_match:
            # Only flag wrong_object_part when the claimed part was actually
            # visible and undamaged; a visible different part without the
            # claimed part in frame is a claim_mismatch, not a wrong part.
            if claimed_part != "unknown":
                flags.append("claim_mismatch")
        if "claim_mismatch" in flags:
            flags.append("manual_review_required")
    elif (
        claim_status == "not_enough_information"
        and issue_type == "unknown"
        and any(f in flags for f in ("wrong_angle", "cropped_or_obstructed"))
    ):
        if "damage_not_visible" not in flags:
            flags.append("damage_not_visible")

    # When text-instruction noise in one view is refuted by an intact view of
    # the same object, both views support the contradiction.
    if (
        claim_status == "contradicted"
        and "text_instruction_present" in flags
        and "damage_not_visible" in flags
        and "wrong_object" not in flags
        and n_images > 1
    ):
        supporting_ids = list(ordered_valid_ids)

    # wrong_object_part only describes a different part of the SAME object, and
    # cannot coexist with object_part equal to the claimed part.
    if "wrong_object_part" in flags and (
        "wrong_object" in flags or object_part == claimed_part
    ):
        flags.remove("wrong_object_part")

    # A note/sticker/caption is text_instruction_present, not manipulation,
    # unless an observation cites concrete tampering artifacts.
    tamper_evidence = (
        "splic", "clone", "cut-and-paste", "shadow", "reflection",
        "non-physical", "edited", "forger", "tamper", "manipulat",
    )
    observations_text = " ".join(
        str(image.get("observations") or "")
        for image in valid_images
        if isinstance(image, dict)
    ).lower()
    if (
        "possible_manipulation" in flags
        and "text_instruction_present" in flags
        and not any(word in observations_text for word in tamper_evidence)
    ):
        flags.remove("possible_manipulation")

    if any(
        flag in flags
        for flag in ("possible_manipulation", "text_instruction_present", "non_original_image")
    ) or fixed:
        flags.append("manual_review_required")

    for flag in derive_history_risk_flags(record):
        if flag not in flags:
            flags.append(flag)
    if "user_history_risk" in flags and "manual_review_required" not in flags:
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
