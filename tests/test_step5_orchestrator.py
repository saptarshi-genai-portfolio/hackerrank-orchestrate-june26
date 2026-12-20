from pathlib import Path

import pandas as pd

from code import orchestrator


REPO_ROOT = Path(__file__).resolve().parents[1]


def _requirements():
    return pd.read_csv(REPO_ROOT / "dataset" / "evidence_requirements.csv")


def _claim_row(image_path, **overrides):
    row = {
        "user_id": "user_001",
        "image_paths": str(image_path),
        "user_claim": "Customer: my door is dented",
        "claim_object": "car",
        "past_claim_count": 3,
        "rejected_claim": 1,
        "last_90_days_claim_count": 2,
        "history_flags": "none",
        "history_summary": "Moderate claim history.",
    }
    row.update(overrides)
    return row


def _install_spies(monkeypatch):
    seen = {"prompt_kwargs": None, "prompt": None}

    def fake_build(**kwargs):
        seen["prompt_kwargs"] = kwargs
        return {"system_prompt": "system", "user_content": []}

    def fake_call(prompt):
        seen["prompt"] = prompt
        return {"ok": True}

    monkeypatch.setattr(orchestrator, "build_review_prompt", fake_build)
    monkeypatch.setattr(orchestrator, "call_vlm", fake_call)
    return seen


class TestReviewClaimFallback:
    def test_fallback_row_short_circuits_before_steps_4_and_5(self, monkeypatch):
        seen = _install_spies(monkeypatch)
        row = _claim_row("missing.jpg")

        result = orchestrator.review_claim(
            row, _requirements(), dataset_root="/nonexistent"
        )

        assert seen["prompt_kwargs"] is None
        assert seen["prompt"] is None
        assert "vlm_response" not in result
        assert result["claim_status"] == "not_enough_information"
        assert result["valid_image"] is False

    def test_empty_valid_images_list_short_circuits(self, monkeypatch):
        seen = _install_spies(monkeypatch)
        monkeypatch.setattr(
            orchestrator, "process_record", lambda *args, **kwargs: {"valid_images": []}
        )

        result = orchestrator.review_claim(_claim_row("unused.jpg"), _requirements())

        assert seen["prompt_kwargs"] is None
        assert result == {"valid_images": []}


class TestReviewClaimValidRow:
    def test_builds_prompt_calls_vlm_and_attaches_response(
        self, monkeypatch, tmp_path, make_image
    ):
        image = make_image(tmp_path / "img_1.jpg")
        row = _claim_row(image)
        original = dict(row)
        seen = _install_spies(monkeypatch)

        result = orchestrator.review_claim(row, _requirements(), dataset_root="/")

        assert row == original
        assert result["vlm_response"] == {"ok": True}
        assert seen["prompt"] == {"system_prompt": "system", "user_content": []}

        kwargs = seen["prompt_kwargs"]
        assert kwargs["user_claim"] == "Customer: my door is dented"
        assert kwargs["claim_object"] == "car"
        assert kwargs["claimed_issue_type"] == "dent"
        assert kwargs["claimed_object_part"] == "door"
        assert kwargs["applicable_requirements"]
        assert [image["image_id"] for image in kwargs["valid_images"]] == ["img_1"]
        assert kwargs["user_history"] == {
            "past_claim_count": 3,
            "rejected_claim": 1,
            "last_90_days_claim_count": 2,
            "history_flags": "none",
            "history_summary": "Moderate claim history.",
        }

    def test_explicit_history_is_used(self, monkeypatch, tmp_path, make_image):
        image = make_image(tmp_path / "img_1.jpg")
        row = _claim_row(image, past_claim_count=999)
        explicit = {"past_claim_count": 42}
        seen = _install_spies(monkeypatch)

        orchestrator.review_claim(
            row, _requirements(), dataset_root="/", user_history=explicit
        )

        assert seen["prompt_kwargs"]["user_history"] is explicit


class TestRequirementsSync:
    def test_root_and_shipped_requirements_are_identical(self):
        root_requirements = (REPO_ROOT / "requirements.txt").read_bytes()
        shipped_requirements = (REPO_ROOT / "code" / "requirements.txt").read_bytes()
        assert root_requirements == shipped_requirements
