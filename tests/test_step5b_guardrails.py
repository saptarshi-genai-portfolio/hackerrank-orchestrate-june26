from copy import deepcopy
from pathlib import Path

import pandas as pd
import pytest

from code import orchestrator
from code.guardrails import (
    CLAIM_STATUS,
    apply_guardrails,
    derive_claim_status,
    derive_evidence_standard,
    derive_history_risk_flags,
    derive_manual_review_flags,
    derive_severity,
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


REPO_ROOT = Path(__file__).resolve().parents[1]


def _response(**overrides):
    response = {
        "visible_issue_type": "scratch",
        "visible_object_part": "front_bumper",
        "severity": "low",
        "risk_flags": ["none"],
        "supporting_image_ids": ["img_2"],
        "text_instruction_present": False,
        "requirement_checks": [],
        "justification": "Visible evidence in img_2.",
    }
    response.update(overrides)
    return response


def _record(vlm_response, **overrides):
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
        "vlm_response": vlm_response,
    }
    record.update(overrides)
    return record


def _flags(result):
    value = result["risk_flags"]
    return [] if value == "none" else value.split(";")


class TestNormalization:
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


class TestDeriveEvidenceStandard:
    def test_branch_1_no_valid_images(self):
        met, reason = derive_evidence_standard(
            {"valid_images": []}, "dent", ["none"], []
        )
        assert met is False
        assert reason == "No usable images were provided"

    def test_branch_2_wrong_object(self):
        met, reason = derive_evidence_standard(
            _record(_response()), "dent", ["wrong_object"], []
        )
        assert met is False
        assert reason == "Submitted images do not show the claimed object"

    def test_branch_3_issue_none(self):
        met, reason = derive_evidence_standard(_record(_response()), "none", ["none"], [])
        assert met is True
        assert reason == "Relevant area visible and undamaged; sufficient to evaluate"

    def test_branch_4_all_checks_satisfied(self):
        checks = [
            {"requirement_id": "REQ_A", "satisfied": True},
            {"requirement_id": "REQ_B", "satisfied": True},
        ]
        met, reason = derive_evidence_standard(
            _record(_response()), "scratch", ["none"], checks
        )
        assert met is True
        assert reason == "All minimum evidence requirements satisfied"

    def test_branch_5_some_checks_unsatisfied(self):
        checks = [
            {"requirement_id": "REQ_A", "satisfied": True},
            {"requirement_id": "REQ_B", "satisfied": False},
        ]
        met, reason = derive_evidence_standard(
            _record(_response()), "scratch", ["none"], checks
        )
        assert met is False
        assert reason == "Missing required evidence: REQ_B"

    def test_branch_6_visible_unknown(self):
        met, reason = derive_evidence_standard(
            _record(_response()), "unknown", ["none"], []
        )
        assert met is False
        assert reason == "Damage not clearly visible in submitted images"

    def test_branch_7_uses_justification(self):
        met, reason = derive_evidence_standard(
            _record(_response(justification="Because img_2.")),
            "dent",
            ["none"],
            [],
        )
        assert met is True
        assert reason == "Because img_2."


class TestDeriveClaimStatus:
    @staticmethod
    def _status(claimed, claimed_part, issue, part, flags, evidence):
        record = {
            "claimed_issue_type": claimed,
            "claimed_object_part": claimed_part,
        }
        return derive_claim_status(record, issue, part, flags, evidence)

    def test_branch_1_no_evidence(self):
        assert self._status("dent", "door", "dent", "door", ["none"], False) == (
            "not_enough_information"
        )

    def test_branch_2_wrong_object(self):
        assert self._status(
            "dent", "door", "dent", "door", ["wrong_object"], True
        ) == "not_enough_information"

    def test_branch_3_claimed_none_visible_none(self):
        assert self._status("none", "unknown", "none", "unknown", ["none"], True) == (
            "supported"
        )

    def test_branch_4_claimed_none_visible_scratch(self):
        assert self._status(
            "none", "unknown", "scratch", "front_bumper", ["none"], True
        ) == "contradicted"

    def test_branch_5_claimed_dent_visible_none(self):
        assert self._status("dent", "door", "none", "door", ["none"], True) == (
            "contradicted"
        )

    def test_branch_6_claimed_none_visible_unknown(self):
        assert self._status("none", "unknown", "unknown", "unknown", ["none"], False) == (
            "not_enough_information"
        )

    def test_branch_7_agreement(self):
        assert self._status("dent", "door", "dent", "door", ["none"], True) == (
            "supported"
        )
        assert self._status("unknown", "unknown", "dent", "door", ["none"], True) == (
            "supported"
        )

    def test_branch_8_mismatch(self):
        assert self._status("dent", "door", "scratch", "door", ["none"], True) == (
            "contradicted"
        )


class TestDeriveSeverity:
    def test_issue_none_forces_none(self):
        assert derive_severity("none", "high") == "none"

    def test_issue_unknown_forces_unknown(self):
        assert derive_severity("unknown", "high") == "unknown"

    def test_real_issue_uses_normalized_severity(self):
        assert derive_severity("scratch", "HIGH") == "high"
        assert derive_severity("scratch", "severe") == "unknown"

    def test_real_issue_with_vlm_none_becomes_unknown(self):
        assert derive_severity("scratch", "none") == "unknown"


class TestDeriveHistoryRiskFlags:
    def test_last_90_days_threshold(self):
        flags = derive_history_risk_flags({"last_90_days_claim_count": 5})
        assert flags == ["user_history_risk"]

    def test_rejection_ratio_threshold(self):
        flags = derive_history_risk_flags(
            {"past_claim_count": 10, "rejected_claim": 3}
        )
        assert flags == ["user_history_risk"]

    def test_history_flags_text(self):
        flags = derive_history_risk_flags({"history_flags": "prior dispute"})
        assert flags == ["user_history_risk"]

    def test_no_flags(self):
        assert derive_history_risk_flags(
            {
                "last_90_days_claim_count": 4,
                "past_claim_count": 10,
                "rejected_claim": 2,
                "history_flags": "none",
            }
        ) == []
        assert derive_history_risk_flags({}) == []


class TestDeriveManualReviewFlags:
    @pytest.mark.parametrize(
        "flags,status,evidence",
        [
            (["possible_manipulation"], "not_enough_information", True),
            (["text_instruction_present"], "not_enough_information", True),
            (["non_original_image"], "not_enough_information", True),
            (["user_history_risk"], "supported", True),
            (["wrong_object"], "not_enough_information", False),
        ],
    )
    def test_each_trigger(self, flags, status, evidence):
        assert derive_manual_review_flags({}, flags, status, evidence) == [
            "manual_review_required"
        ]

    def test_no_trigger(self):
        assert derive_manual_review_flags({}, ["none"], "supported", True) == []


class TestApplyGuardrails:
    def test_observed_response_produces_final_row(self, observed_vlm_response):
        result = apply_guardrails(_record(observed_vlm_response))

        assert all(column in result for column in OUTPUT_COLUMNS)
        assert result["issue_type"] in ALLOWED_ISSUE_TYPES
        assert result["severity"] in ALLOWED_SEVERITIES
        assert result["object_part"] in ALLOWED_OBJECT_PARTS["car"]
        assert result["claim_status"] in CLAIM_STATUS
        assert result["evidence_standard_met"] is True
        assert result["claim_status"] == "supported"
        assert result["issue_type"] == "scratch"
        assert result["object_part"] == "front_bumper"
        assert result["severity"] == "low"
        assert result["supporting_image_ids"] == "img_2"
        assert result["risk_flags"] == "none"
        assert result["valid_image"] is True

    def test_does_not_mutate_record(self, observed_vlm_response):
        record = _record(observed_vlm_response)
        original = deepcopy(record)
        result = apply_guardrails(record)

        assert record == original
        assert result is not record
        assert result["vlm_response"] is record["vlm_response"]

    def test_fallback_shallow_copy_unchanged(self):
        fallback = {"claim_status": "not_enough_information", "valid_image": False}
        result = apply_guardrails(fallback)
        assert result == fallback
        assert result is not fallback

    def test_synthetic_mismatch(self, observed_vlm_response):
        record = _record(observed_vlm_response, claimed_issue_type="dent")
        result = apply_guardrails(record)

        assert result["claim_status"] == "contradicted"
        assert "claim_mismatch" in _flags(result)

    def test_synthetic_history_risk(self, observed_vlm_response):
        record = _record(observed_vlm_response, last_90_days_claim_count=10)
        result = apply_guardrails(record)

        assert "user_history_risk" in _flags(result)
        assert "manual_review_required" in _flags(result)

    def test_claimed_none_visible_none_is_supported(self, observed_vlm_response):
        response = _response(
            visible_issue_type="none",
            visible_object_part="unknown",
            severity="high",
        )
        record = _record(
            response, claimed_issue_type="none", claimed_object_part="unknown"
        )
        result = apply_guardrails(record)
        assert result["claim_status"] == "supported"

    def test_claimed_none_visible_scratch_is_contradicted(self, observed_vlm_response):
        record = _record(observed_vlm_response, claimed_issue_type="none")
        result = apply_guardrails(record)
        assert result["claim_status"] == "contradicted"

    def test_claimed_none_visible_unknown_is_not_enough_information(self):
        response = _response(
            visible_issue_type="unknown", visible_object_part="unknown"
        )
        record = _record(
            response, claimed_issue_type="none", claimed_object_part="unknown"
        )
        result = apply_guardrails(record)
        assert result["claim_status"] == "not_enough_information"

    def test_output_invariants(self, observed_vlm_response):
        responses = [
            observed_vlm_response,
            _response(
                visible_issue_type="none",
                visible_object_part="front_bumper",
                severity="high",
            ),
            _response(
                visible_issue_type="unknown",
                visible_object_part="unknown",
                severity="high",
            ),
            _response(supporting_image_ids=["hallucinated"]),
        ]
        for response in responses:
            result = apply_guardrails(_record(response))
            assert all(column in result for column in OUTPUT_COLUMNS)
            assert result["issue_type"] in ALLOWED_ISSUE_TYPES
            assert result["severity"] in ALLOWED_SEVERITIES
            assert result["claim_status"] in CLAIM_STATUS
            assert all(flag in ALLOWED_RISK_FLAGS for flag in _flags(result))
            assert (result["severity"] == "none") == (result["issue_type"] == "none")
            if result["claim_status"] == "not_enough_information":
                assert result["supporting_image_ids"] == "none"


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
