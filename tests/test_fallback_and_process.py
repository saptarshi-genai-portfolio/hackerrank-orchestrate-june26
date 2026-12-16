import pandas as pd

from code.record_processor import OUTPUT_COLUMNS, fallback_output, process_record


def _base_row(**overrides):
    row = {
        "user_id": "u1",
        "image_paths": "images/test/case_001/img_1.jpg",
        "user_claim": "Customer: my door is dented",
        "claim_object": "car",
    }
    row.update(overrides)
    return row


class TestFallbackOutput:
    def test_returns_complete_14_column_dict(self):
        result = fallback_output(_base_row())
        assert list(result.keys()) == OUTPUT_COLUMNS
        assert len(result) == 14

    def test_fallback_fields(self):
        row = _base_row(user_id="user_99", image_paths="missing.jpg", user_claim="hello", claim_object="laptop")
        result = fallback_output(row)

        assert result["user_id"] == "user_99"
        assert result["image_paths"] == "missing.jpg"
        assert result["user_claim"] == "hello"
        assert result["claim_object"] == "laptop"
        assert result["evidence_standard_met"] is False
        assert result["evidence_standard_met_reason"] == "No valid/readable images were provided."
        assert result["risk_flags"] == "none"
        assert result["issue_type"] == "unknown"
        assert result["object_part"] == "unknown"
        assert result["claim_status"] == "not_enough_information"
        assert result["claim_status_justification"] == "No valid image evidence could be loaded for review."
        assert result["supporting_image_ids"] == "none"
        assert result["valid_image"] is False
        assert result["severity"] == "unknown"


class TestProcessRecord:
    def test_all_invalid_images_returns_fallback_shape(self, tmp_path):
        reqs = pd.read_csv("dataset/evidence_requirements.csv")
        row = _base_row(image_paths=str(tmp_path / "missing.jpg"))
        result = process_record(row, reqs, dataset_root="/")
        assert list(result.keys()) == OUTPUT_COLUMNS
        assert result["valid_image"] is False
        assert result["claim_status"] == "not_enough_information"

    def test_valid_image_returns_in_progress_record(self, tmp_path, make_image):
        reqs = pd.read_csv("dataset/evidence_requirements.csv")
        img = make_image(tmp_path / "img_1.jpg")
        row = _base_row(image_paths=str(img))
        result = process_record(row, reqs, dataset_root="/")

        assert result["claimed_issue_type"] == "dent"
        assert result["claimed_object_part"] == "door"
        assert isinstance(result["applicable_requirements"], list)
        assert result["applicable_requirements"]
        assert len(result["valid_images"]) == 1
        assert result["valid_images"][0]["image_id"] == "img_1"
        assert result["invalid_image_paths"] == []

    def test_empty_image_paths_returns_fallback_no_crash(self):
        reqs = pd.read_csv("dataset/evidence_requirements.csv")
        result = process_record(_base_row(image_paths=""), reqs, dataset_root="dataset")
        assert result["valid_image"] is False
        assert result["claim_status"] == "not_enough_information"

    def test_semicolon_only_image_paths_returns_fallback_no_crash(self):
        reqs = pd.read_csv("dataset/evidence_requirements.csv")
        result = process_record(_base_row(image_paths=" ; ; "), reqs, dataset_root="dataset")
        assert result["valid_image"] is False
        assert list(result.keys()) == OUTPUT_COLUMNS


class TestCrossCuttingInvariants:
    def test_fallback_outputs_are_complete_and_enum_safe(self, tmp_path):
        reqs = pd.read_csv("dataset/evidence_requirements.csv")
        rows = [
            _base_row(user_id="u1", claim_object="car", image_paths=str(tmp_path / "nope1.jpg")),
            _base_row(user_id="u2", claim_object="laptop", image_paths=""),
            _base_row(user_id="u3", claim_object="package", image_paths=" ; "),
            _base_row(user_id="u4", claim_object="car", image_paths=str(tmp_path / "missing.png")),
        ]

        allowed_issue_types = {
            "dent", "scratch", "crack", "glass_shatter", "broken_part", "missing_part",
            "torn_packaging", "crushed_packaging", "water_damage", "stain", "none", "unknown",
        }
        allowed_statuses = {"supported", "contradicted", "not_enough_information"}
        allowed_severities = {"none", "low", "medium", "high", "unknown"}
        allowed_parts = {
            "car": {"front_bumper", "rear_bumper", "door", "hood", "windshield", "side_mirror", "headlight", "taillight", "fender", "quarter_panel", "body", "unknown"},
            "laptop": {"screen", "keyboard", "trackpad", "hinge", "lid", "corner", "port", "base", "body", "unknown"},
            "package": {"box", "package_corner", "package_side", "seal", "label", "contents", "item", "unknown"},
        }

        for row in rows:
            result = process_record(row, reqs, dataset_root="/")
            assert list(result.keys()) == OUTPUT_COLUMNS
            assert result["claim_status"] in allowed_statuses
            assert result["issue_type"] in allowed_issue_types
            assert result["severity"] in allowed_severities
            assert result["object_part"] in allowed_parts[row["claim_object"]]
            assert (result["severity"] == "none") == (result["issue_type"] == "none")
            assert result["supporting_image_ids"] == "none"
            assert isinstance(result["valid_image"], bool)
            assert isinstance(result["evidence_standard_met"], bool)
