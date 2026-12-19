import pytest
from google import genai
from pydantic import ValidationError

from code.prompt_builder import (
    ALLOWED_CLAIM_STATUSES,
    ALLOWED_ISSUE_TYPES,
    ALLOWED_OBJECT_PARTS,
    ALLOWED_RISK_FLAGS,
    ALLOWED_SEVERITIES,
    QUALITY_ISSUE_FLAGS,
    RESPONSE_JSON_SCHEMA,
    build_response_schema,
)
from code.schemas import QualityFlag, ReviewResponse

_EXPECTED_FIELD_ORDER = [
    "per_image_observations",
    "requirement_checks",
    "valid_image",
    "evidence_standard_met",
    "evidence_standard_met_reason",
    "issue_type",
    "object_part",
    "severity",
    "claim_status",
    "claim_status_justification",
    "supporting_image_ids",
    "risk_flags",
]

_EXPECTED_QUALITY_FLAGS = (
    "blurry_image",
    "cropped_or_obstructed",
    "low_light_or_glare",
    "wrong_angle",
    "wrong_object",
    "possible_manipulation",
    "non_original_image",
)


def _walk_nodes(node):
    yield node
    if isinstance(node, dict):
        for child in node.get("properties", {}).values():
            yield from _walk_nodes(child)
        items = node.get("items")
        if isinstance(items, dict):
            yield from _walk_nodes(items)


def _walk_keys(node):
    if isinstance(node, dict):
        for key, value in node.items():
            yield key
            yield from _walk_keys(value)
    elif isinstance(node, list):
        for item in node:
            yield from _walk_keys(item)


def test_real_genai_client_is_forbidden():
    with pytest.raises(RuntimeError, match="Real genai.Client use is forbidden in tests"):
        genai.Client()


def test_every_property_has_non_empty_description():
    for node in _walk_nodes(RESPONSE_JSON_SCHEMA):
        if isinstance(node, dict) and "type" in node:
            description = node.get("description")
            assert isinstance(description, str) and description.strip()


def test_enums_match_allowed_tuples():
    props = RESPONSE_JSON_SCHEMA["properties"]
    quality_items = props["per_image_observations"]["items"]["properties"]["quality_issues"]["items"]

    assert tuple(props["issue_type"]["enum"]) == ALLOWED_ISSUE_TYPES
    assert tuple(props["severity"]["enum"]) == ALLOWED_SEVERITIES
    assert tuple(props["claim_status"]["enum"]) == ALLOWED_CLAIM_STATUSES
    assert tuple(props["risk_flags"]["items"]["enum"]) == ALLOWED_RISK_FLAGS
    assert tuple(flag.value for flag in QualityFlag) == _EXPECTED_QUALITY_FLAGS
    assert QUALITY_ISSUE_FLAGS == _EXPECTED_QUALITY_FLAGS
    assert tuple(quality_items["enum"]) == _EXPECTED_QUALITY_FLAGS

    for claim_object in ("car", "laptop", "package"):
        obj_schema = build_response_schema(claim_object)
        assert obj_schema["properties"]["object_part"]["enum"] == list(
            ALLOWED_OBJECT_PARTS[claim_object]
        )

    assert build_response_schema("rocket")["properties"]["object_part"]["enum"] == ["unknown"]


def test_no_refs_defs_or_titles_and_strict_objects():
    forbidden = {"$ref", "$defs", "title"}
    found = set(_walk_keys(RESPONSE_JSON_SCHEMA))
    assert found.isdisjoint(forbidden)

    for node in _walk_nodes(RESPONSE_JSON_SCHEMA):
        if isinstance(node, dict) and node.get("type") == "object":
            assert node.get("additionalProperties") is False
            assert node.get("required") == list(node["properties"].keys())

    assert list(RESPONSE_JSON_SCHEMA["properties"].keys()) == _EXPECTED_FIELD_ORDER
    assert RESPONSE_JSON_SCHEMA["required"] == _EXPECTED_FIELD_ORDER

    first = build_response_schema("car")
    second = build_response_schema("car")
    assert first == second
    assert first is not second


class TestReviewResponseValidation:
    def test_accepts_valid_sample(self, observed_vlm_response):
        model = ReviewResponse.model_validate(observed_vlm_response)
        assert model.claim_status.value == "supported"
        assert model.issue_type.value == "scratch"
        assert model.object_part == "front_bumper"
        assert model.severity.value == "low"

    def test_rejects_invalid_claim_status(self, observed_vlm_response):
        bad = dict(observed_vlm_response, claim_status="maybe")
        with pytest.raises(ValidationError):
            ReviewResponse.model_validate(bad)

    def test_rejects_missing_field(self, observed_vlm_response):
        bad = dict(observed_vlm_response)
        del bad["severity"]
        with pytest.raises(ValidationError):
            ReviewResponse.model_validate(bad)

    def test_rejects_extra_field(self, observed_vlm_response):
        bad = dict(observed_vlm_response, unexpected_key="oops")
        with pytest.raises(ValidationError):
            ReviewResponse.model_validate(bad)
