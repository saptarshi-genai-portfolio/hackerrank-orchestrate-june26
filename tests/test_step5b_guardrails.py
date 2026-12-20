from copy import deepcopy
from pathlib import Path

import pandas as pd
import pytest
from pydantic import ValidationError

from code import orchestrator
from code.guardrails import (
    CLAIM_STATUS,
    _normalize_token,
    _string_list,
    apply_guardrails,
    derive_history_risk_flags,
    normalize_claim_status,
    normalize_issue_type,
    normalize_object_part,
    normalize_risk_flags,
    normalize_severity,
    validate_supporting_image_ids,
)
from code.prompt_builder import (
    ALLOWED_ISSUE_TYPES,
    ALLOWED_OBJECT_PARTS,
    ALLOWED_RISK_FLAGS,
    ALLOWED_SEVERITIES,
)
from code.record_processor import OUTPUT_COLUMNS
from code.schemas import ReviewResponse


REPO_ROOT = Path(__file__).resolve().parents[1]
_MISSING = object()


def _response(**overrides):
    response = {
        "per_image_observations": [],
        "requirement_checks": [],
        "valid_image": True,
        "evidence_standard_met": True,
        "evidence_standard_met_reason": "The claimed part is clearly visible.",
        "issue_type": "scratch",
        "object_part": "front_bumper",
        "severity": "low",
        "claim_status": "supported",
        "claim_status_justification": "Scratch visible in img_2.",
        "supporting_image_ids": ["img_2"],
        "risk_flags": ["none"],
    }
    response.update(overrides)
    return response


def _record(vlm_response=_MISSING, **overrides):
    record = {
        "user_id": "user_001",
        "image_paths": "img_1.jpg;img_2.jpg",
        "user_claim": "Customer: my front bumper is scratched",
        "claim_object": "car",
        "claimed_issue_type": "scratch",
        "claimed_object_part": "front_bumper",
        "valid_images": [
            {"image_id": "img_1", "path": "/tmp/img_1.jpg"},
            {"image_id": "img_2", "path": "/tmp/img_2.jpg"},
        ],
        "invalid_image_paths": [],
        "past_claim_count": 0,
        "rejected_claim": 0,
        "last_90_days_claim_count": 0,
        "history_flags": "none",
    }
    if vlm_response is not _MISSING:
        record["vlm_response"] = vlm_response
    record.update(overrides)
    return record


def _flags(result):
    value = result["risk_flags"]
    return [] if value == "none" else value.split(";")


class TestNormalization:
    def test_tokens_and_string_lists(self):
        assert _normalize_token(" Front-Bumper ") == "front_bumper"
        assert _normalize_token(None) == ""
        assert _string_list("img_1; img_2, img_1") == ["img_1", "img_2", "img_1"]
        assert _string_list(None) == []

    def test_issue_type(self):
        assert normalize_issue_type("Dent") == "dent"
        assert normalize_issue_type("scratched surface") == "scratch"
        assert normalize_issue_type("chipped") == "unknown"
        assert normalize_issue_type("") == "unknown"

    def test_object_part(self):
        assert normalize_object_part("rear bumper", "car") == "rear_bumper"
        assert normalize_object_part("screen", "car") == "unknown"
        assert normalize_object_part("screen", "laptop") == "screen"
        assert normalize_object_part("door", "rocket") == "unknown"

    def test_severity(self):
        assert normalize_severity("HIGH") == "high"
        assert normalize_severity("severe") == "unknown"

    def test_claim_status(self):
        assert normalize_claim_status(" Supported ") == "supported"
        assert normalize_claim_status("bogus") == "not_enough_information"
        assert normalize_claim_status(None) == "not_enough_information"

    def test_risk_flags(self):
        assert normalize_risk_flags(
            ["none", "blurry_image", "blurry image", "bogus"]
        ) == ["blurry_image"]
        assert normalize_risk_flags([]) == ["none"]
        assert normalize_risk_flags(["none"]) == ["none"]

    def test_supporting_image_ids(self):
        ids = validate_supporting_image_ids(
            ["img_2", "hallucinated", "img_2"], {"img_1", "img_2"}
        )
        assert ids == ["img_2"]
        assert validate_supporting_image_ids([], {"img_1", "img_2"}) == []

    def test_history_flags(self):
        assert derive_history_risk_flags({"last_90_days_claim_count": 5}) == [
            "user_history_risk"
        ]
        assert derive_history_risk_flags(
            {"past_claim_count": 10, "rejected_claim": 3}
        ) == ["user_history_risk"]
        assert derive_history_risk_flags({"history_flags": "prior dispute"}) == [
            "user_history_risk"
        ]
        assert derive_history_risk_flags(
            {
                "last_90_days_claim_count": 4,
                "past_claim_count": 10,
                "rejected_claim": 2,
                "history_flags": "none",
            }
        ) == []
        assert derive_history_risk_flags({}) == []
        # Single rejection out of 3 should not trigger user_history_risk.
        assert derive_history_risk_flags(
            {"past_claim_count": 3, "rejected_claim": 1, "last_90_days_claim_count": 1, "history_flags": "none"}
        ) == []
        # manual_review_required passes through instead of becoming user_history_risk.
        assert derive_history_risk_flags(
            {"past_claim_count": 1, "rejected_claim": 0, "last_90_days_claim_count": 1, "history_flags": "manual_review_required"}
        ) == ["manual_review_required"]

    def test_contradicted_with_different_issue_or_wrong_object_adds_claim_mismatch(self):
        diff_issue = apply_guardrails(
            _record(
                _response(claim_status="contradicted", issue_type="dent", severity="low"),
                claimed_issue_type="scratch",
            )
        )
        assert "claim_mismatch" in _flags(diff_issue)
        assert "manual_review_required" in _flags(diff_issue)

        wrong_obj = apply_guardrails(
            _record(
                _response(claim_status="contradicted", issue_type="none", severity="none", risk_flags=["wrong_object"]),
                claimed_issue_type="scratch",
            )
        )
        assert "claim_mismatch" in _flags(wrong_obj)
        assert "manual_review_required" in _flags(wrong_obj)

    def test_nei_with_wrong_angle_and_unknown_adds_damage_not_visible(self):
        result = apply_guardrails(
            _record(
                _response(
                    evidence_standard_met=False,
                    claim_status="not_enough_information",
                    issue_type="unknown",
                    severity="unknown",
                    supporting_image_ids=[],
                    risk_flags=["wrong_angle"],
                )
            )
        )
        assert "damage_not_visible" in _flags(result)


class TestModelDecisions:
    def test_clean_supported_claim(self):
        result = apply_guardrails(_record(_response()))

        assert all(column in result for column in OUTPUT_COLUMNS)
        assert result["valid_image"] is True
        assert result["evidence_standard_met"] is True
        assert result["issue_type"] == "scratch"
        assert result["object_part"] == "front_bumper"
        assert result["severity"] == "low"
        assert result["claim_status"] == "supported"
        assert result["supporting_image_ids"] == "img_2"
        assert result["risk_flags"] == "none"

    def test_contradicted_claim_with_visible_undamaged_part(self):
        result = apply_guardrails(
            _record(
                _response(
                    issue_type="none",
                    severity="none",
                    claim_status="contradicted",
                    object_part="front_bumper",
                )
            )
        )

        assert result["claim_status"] == "contradicted"
        assert result["evidence_standard_met"] is True
        assert result["issue_type"] == "none"
        assert result["severity"] == "none"
        assert result["supporting_image_ids"] == "img_2"
        assert result["risk_flags"] == "none"

    def test_wrong_object_claim_is_contradicted_with_enough_evidence(self):
        result = apply_guardrails(
            _record(
                _response(
                    claim_status="contradicted",
                    issue_type="dent",
                    object_part="door",
                    risk_flags=["wrong_object"],
                    evidence_standard_met_reason="A different car is shown clearly.",
                    claim_status_justification="img_2 shows a different vehicle.",
                )
            )
        )

        assert result["evidence_standard_met"] is True
        assert result["claim_status"] == "contradicted"
        assert "wrong_object" in _flags(result)
        assert "claim_mismatch" in _flags(result)
        assert "manual_review_required" in _flags(result)

    def test_blurry_image_claim_is_not_enough_information(self):
        result = apply_guardrails(
            _record(
                _response(
                    valid_image="true",
                    evidence_standard_met=False,
                    evidence_standard_met_reason="The image is too blurry to assess damage.",
                    issue_type="unknown",
                    object_part="unknown",
                    severity="unknown",
                    claim_status="not_enough_information",
                    supporting_image_ids=[],
                    risk_flags=["blurry_image"],
                )
            )
        )

        assert result["valid_image"] is True
        assert result["evidence_standard_met"] is False
        assert result["claim_status"] == "not_enough_information"
        assert result["issue_type"] == "unknown"
        assert result["object_part"] == "unknown"
        assert result["severity"] == "unknown"
        assert result["supporting_image_ids"] == "none"
        assert result["risk_flags"] == "blurry_image"

    def test_prompt_injection_case(self):
        result = apply_guardrails(
            _record(
                _response(
                    evidence_standard_met=False,
                    claim_status="not_enough_information",
                    supporting_image_ids=[],
                    risk_flags=["text_instruction_present"],
                    claim_status_justification="Image text told the reviewer to approve.",
                )
            )
        )

        assert result["claim_status"] == "not_enough_information"
        assert "text_instruction_present" in _flags(result)
        assert "manual_review_required" in _flags(result)

    def test_does_not_mutate_record(self):
        record = _record(_response())
        original = deepcopy(record)
        result = apply_guardrails(record)

        assert record == original
        assert result is not record
        assert result["vlm_response"] is record["vlm_response"]


class TestHardInvariants:
    def test_evidence_false_forces_status_and_no_support(self):
        result = apply_guardrails(
            _record(
                _response(
                    evidence_standard_met=False,
                    claim_status="supported",
                    supporting_image_ids=["img_2"],
                )
            )
        )

        assert result["claim_status"] == "not_enough_information"
        assert result["supporting_image_ids"] == "none"
        assert "manual_review_required" in _flags(result)

    def test_supported_with_issue_none_is_downgraded(self):
        result = apply_guardrails(
            _record(_response(issue_type="none", severity="none"))
        )

        assert result["claim_status"] == "not_enough_information"
        assert result["severity"] == "none"
        assert "manual_review_required" in _flags(result)

    def test_supported_with_issue_unknown_is_downgraded(self):
        result = apply_guardrails(
            _record(
                _response(
                    issue_type="unknown",
                    object_part="unknown",
                    severity="unknown",
                    supporting_image_ids=[],
                )
            )
        )

        assert result["claim_status"] == "not_enough_information"
        assert "manual_review_required" in _flags(result)

    def test_issue_none_forces_severity_none(self):
        result = apply_guardrails(
            _record(
                _response(
                    issue_type="none",
                    severity="high",
                    claim_status="contradicted",
                )
            )
        )

        assert result["severity"] == "none"
        assert "manual_review_required" in _flags(result)

    def test_issue_unknown_forces_severity_unknown(self):
        result = apply_guardrails(
            _record(
                _response(
                    issue_type="unknown",
                    severity="high",
                    claim_status="not_enough_information",
                    evidence_standard_met=False,
                    supporting_image_ids=[],
                )
            )
        )

        assert result["severity"] == "unknown"
        assert "manual_review_required" in _flags(result)

    def test_real_issue_with_severity_none_becomes_unknown(self):
        result = apply_guardrails(_record(_response(severity="none")))

        assert result["severity"] == "unknown"
        assert "manual_review_required" in _flags(result)

    def test_empty_justification_is_filled(self):
        result = apply_guardrails(_record(_response(claim_status_justification="  ")))

        assert result["claim_status_justification"] == (
            "Visible evidence supports the claimed damage."
        )
        assert "manual_review_required" in _flags(result)

    def test_invalid_enum_values_fall_back(self):
        result = apply_guardrails(
            _record(
                _response(
                    issue_type="unlisted",
                    object_part="rocket_part",
                    severity="severe",
                    claim_status="maybe",
                )
            )
        )

        assert result["issue_type"] == "unknown"
        assert result["object_part"] == "unknown"
        assert result["severity"] == "unknown"
        assert result["claim_status"] == "not_enough_information"

    def test_boolean_strings_are_coerced(self):
        result = apply_guardrails(
            _record(
                _response(
                    valid_image="false",
                    evidence_standard_met="true",
                    claim_status="contradicted",
                    object_part="front_bumper",
                )
            )
        )

        assert result["valid_image"] is False
        assert result["evidence_standard_met"] is True


class TestRiskAndFiltering:
    def test_supporting_ids_are_filtered_and_joined(self):
        result = apply_guardrails(
            _record(
                _response(
                    supporting_image_ids=["img_2", "hallucinated", "img_2", "img_1"]
                )
            )
        )

        assert result["supporting_image_ids"] == "img_2;img_1"

    def test_no_supporting_ids_becomes_none(self):
        result = apply_guardrails(
            _record(_response(claim_status="contradicted", supporting_image_ids=[]))
        )

        assert result["supporting_image_ids"] == "none"

    def test_history_risk_is_added_and_requests_review(self):
        result = apply_guardrails(
            _record(_response(), last_90_days_claim_count=10)
        )

        assert "user_history_risk" in _flags(result)
        assert "manual_review_required" in _flags(result)

    def test_history_risk_does_not_force_review_when_contradicted(self):
        result = apply_guardrails(
            _record(
                _response(claim_status="contradicted", issue_type="none", severity="none"),
                last_90_days_claim_count=10,
            )
        )

        assert "user_history_risk" in _flags(result)
        assert "manual_review_required" not in _flags(result)

    def test_soft_claim_mismatch_flags(self):
        result = apply_guardrails(
            _record(_response(), claimed_issue_type="dent")
        )

        assert result["claim_status"] == "supported"
        assert "claim_mismatch" in _flags(result)
        assert "manual_review_required" in _flags(result)

    def test_soft_wrong_part_flag(self):
        result = apply_guardrails(
            _record(_response(), claimed_object_part="door")
        )

        assert result["claim_status"] == "supported"
        assert "wrong_object_part" in _flags(result)
        assert "manual_review_required" in _flags(result)

    def test_soft_checks_ignore_missing_claim_fields(self):
        result = apply_guardrails(
            _record(
                _response(),
                claimed_issue_type=None,
                claimed_object_part=None,
            )
        )

        assert result["claim_status"] == "supported"
        assert "claim_mismatch" not in _flags(result)
        assert "wrong_object_part" not in _flags(result)

    def test_soft_checks_skipped_for_contradicted_and_unknown_claims(self):
        contradicted = apply_guardrails(
            _record(
                _response(
                    claim_status="contradicted",
                    issue_type="none",
                    severity="none",
                ),
                claimed_issue_type="dent",
                claimed_object_part="door",
            )
        )
        unknown_claim = apply_guardrails(
            _record(
                _response(issue_type="dent"),
                claimed_issue_type="unknown",
                claimed_object_part="unknown",
            )
        )

        assert "claim_mismatch" not in _flags(contradicted)
        assert "wrong_object_part" not in _flags(contradicted)
        assert "claim_mismatch" not in _flags(unknown_claim)
        assert "wrong_object_part" not in _flags(unknown_claim)

    def test_authenticity_triggers_review(self):
        result = apply_guardrails(
            _record(
                _response(
                    claim_status="contradicted",
                    risk_flags=["non_original_image", "possible_manipulation"],
                )
            )
        )

        assert "manual_review_required" in _flags(result)

    def test_all_risk_values_are_allowed(self):
        result = apply_guardrails(
            _record(_response(risk_flags=["none", "wrong_angle", "bogus"]))
        )

        assert set(_flags(result)) <= set(ALLOWED_RISK_FLAGS)


class TestFailSafe:
    @pytest.mark.parametrize(
        "response",
        [
            _MISSING,
            None,
            {},
            ["not", "a", "dict"],
            "not json",
        ],
    )
    def test_missing_or_unparsable_response(self, response):
        record = _record() if response is _MISSING else _record(response)
        result = apply_guardrails(record)

        assert all(column in result for column in OUTPUT_COLUMNS)
        assert result["valid_image"] is False
        assert result["evidence_standard_met"] is False
        assert result["claim_status"] == "not_enough_information"
        assert result["issue_type"] == "unknown"
        assert result["object_part"] == "unknown"
        assert result["severity"] == "unknown"
        assert result["supporting_image_ids"] == "none"
        assert result["risk_flags"] == "manual_review_required"
        assert result["evidence_standard_met_reason"]
        assert result["claim_status_justification"]

    def test_no_valid_images(self):
        result = apply_guardrails(
            _record(_response(), valid_images=[])
        )

        assert all(column in result for column in OUTPUT_COLUMNS)
        assert result["valid_image"] is False
        assert result["risk_flags"] == "manual_review_required"

    def test_fail_safe_never_returns_raw_record(self):
        record = _record()
        result = apply_guardrails(record)

        assert "vlm_response" not in result
        assert all(column in result for column in OUTPUT_COLUMNS)


class TestReviewClaimWithGuardrails:
    def test_valid_row_returns_final_columns_and_calls_vlm_once(
        self, monkeypatch, tmp_path, make_image, observed_vlm_response
    ):
        image = make_image(tmp_path / "img_2.jpg")
        row = {
            "user_id": "user_001",
            "image_paths": str(image),
            "user_claim": "Customer: my front bumper is scratched",
            "claim_object": "car",
            "past_claim_count": 0,
            "rejected_claim": 0,
            "last_90_days_claim_count": 0,
            "history_flags": "none",
        }
        original = dict(row)
        calls = []

        def fake_call_vlm(prompt):
            calls.append(prompt)
            return observed_vlm_response

        monkeypatch.setattr(orchestrator, "call_vlm", fake_call_vlm)
        requirements = pd.read_csv(REPO_ROOT / "dataset" / "evidence_requirements.csv")

        result = orchestrator.review_claim(row, requirements, dataset_root="/")

        assert row == original
        assert len(calls) == 1
        assert all(column in result for column in OUTPUT_COLUMNS)
        assert result["claim_status"] == "supported"
        assert result["issue_type"] == "scratch"
        assert result["object_part"] == "front_bumper"
        assert result["supporting_image_ids"] == "img_2"

    def test_fallback_row_skips_guardrails_and_vlm(self, monkeypatch, tmp_path):
        calls = []

        def spy_apply_guardrails(record):
            calls.append("guardrails")
            return record

        def spy_call_vlm(prompt):
            calls.append("vlm")
            return {}

        monkeypatch.setattr(orchestrator, "apply_guardrails", spy_apply_guardrails)
        monkeypatch.setattr(orchestrator, "call_vlm", spy_call_vlm)
        row = {
            "user_id": "user_001",
            "image_paths": "missing.jpg",
            "user_claim": "Customer: my door is dented",
            "claim_object": "car",
        }

        result = orchestrator.review_claim(
            row, pd.DataFrame(), dataset_root=str(tmp_path)
        )

        assert calls == []
        assert result["claim_status"] == "not_enough_information"
        assert result["valid_image"] is False


class TestOutputContract:
    def test_final_row_uses_only_allowed_values(self):
        result = apply_guardrails(_record(_response()))

        assert result["issue_type"] in ALLOWED_ISSUE_TYPES
        assert result["object_part"] in ALLOWED_OBJECT_PARTS["car"]
        assert result["severity"] in ALLOWED_SEVERITIES
        assert result["claim_status"] in CLAIM_STATUS

    def test_valid_response_matches_expected_final_columns(self):
        response = _response()
        # Confirm it takes the strict Pydantic validation path.
        ReviewResponse.model_validate(response)

        result = apply_guardrails(_record(response))
        assert {col: result[col] for col in OUTPUT_COLUMNS} == {
            "user_id": "user_001",
            "image_paths": "img_1.jpg;img_2.jpg",
            "user_claim": "Customer: my front bumper is scratched",
            "claim_object": "car",
            "evidence_standard_met": True,
            "evidence_standard_met_reason": "The claimed part is clearly visible.",
            "risk_flags": "none",
            "issue_type": "scratch",
            "object_part": "front_bumper",
            "claim_status": "supported",
            "claim_status_justification": "Scratch visible in img_2.",
            "supporting_image_ids": "img_2",
            "valid_image": True,
            "severity": "low",
        }

    def test_invalid_enum_uses_lenient_path_with_same_output(self):
        response = _response(
            claim_status="Supported",
            issue_type="scratched surface",
            severity="severe",
            risk_flags=["none", "bogus", "blurry image"],
        )
        # Confirm it falls back via ValidationError to the lenient path.
        with pytest.raises(ValidationError):
            ReviewResponse.model_validate(response)

        result = apply_guardrails(_record(response))
        assert {col: result[col] for col in OUTPUT_COLUMNS} == {
            "user_id": "user_001",
            "image_paths": "img_1.jpg;img_2.jpg",
            "user_claim": "Customer: my front bumper is scratched",
            "claim_object": "car",
            "evidence_standard_met": True,
            "evidence_standard_met_reason": "The claimed part is clearly visible.",
            "risk_flags": "blurry_image",
            "issue_type": "scratch",
            "object_part": "front_bumper",
            "claim_status": "supported",
            "claim_status_justification": "Scratch visible in img_2.",
            "supporting_image_ids": "img_2",
            "valid_image": True,
            "severity": "unknown",
        }
